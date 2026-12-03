from dataclasses import replace

import numpy as np
import pytest

from relight_engine.color import srgb_to_linear
from relight_engine.composite import _depth_guided_smooth
from relight_engine.contracts import CameraModel, EngineSettings, Light, LightingRig, SceneBuffers
from relight_engine.engine import relight
from relight_engine.geometry import backproject_depth, prepare_geometry
from relight_engine.preview import depth_guided_upsample
from relight_engine.shadows import _pcss_penumbra_smooth, ray_visibility


def plane():
    h, w = 32, 40
    rgb = np.tile(np.array([0.11, 0.36, 0.72], np.float32), (h, w, 1))
    depth = np.full((h, w), 2.0, np.float32)
    ones = np.ones_like(depth)
    normals = np.zeros_like(rgb)
    normals[..., 2] = -1
    return SceneBuffers(rgb, depth, ones, ones.copy(), "metric", normals=normals), CameraModel(45, 45, 19.5, 15.5)


@pytest.mark.parametrize("tone_mapping", ["legacy", "aces", "agx"])
def test_additive_preserves_base_channels_and_is_monotone(tone_mapping):
    scene, camera = plane()
    source = LightingRig(ambient_strength=0.18)
    target = LightingRig(ambient_strength=0, lights=(
        Light("red", "directional", color=(1, 0, 0), direction=(0, 0, -1), casts_shadows=False),
    ))
    settings = EngineSettings(operation="add", tone_mapping=tone_mapping, output_exposure=0.75,
                              filmic_highlight_rolloff=True)
    previous = scene.rgb_srgb
    for strength in (0, 0.3, 1, 12):
        rig = replace(target, lights=(replace(target.lights[0], strength=strength),))
        result = relight(scene, camera, source, rig, settings).rgb_srgb
        np.testing.assert_array_equal(result[..., 1:], scene.rgb_srgb[..., 1:])
        assert np.isfinite(result).all()
        assert np.all(result >= previous)
        if strength > 0:
            assert np.all(result[..., 0] > previous[..., 0])
        else:
            np.testing.assert_array_equal(result, previous)
        previous = result


def test_additive_linear_diffuse_respects_soft_mask_once():
    scene, camera = plane()
    scene.specular_level = np.zeros_like(scene.depth)
    scene.lightable_mask[:, :20] = 0.25
    target = LightingRig(ambient_strength=0, lights=(
        Light("white", "directional", strength=0.5, direction=(0, 0, -1), casts_shadows=False),
    ))
    result = relight(scene, camera, LightingRig(ambient_strength=0.8), target,
                     EngineSettings(operation="add")).rgb_srgb
    delta = srgb_to_linear(result) - srgb_to_linear(scene.rgb_srgb)
    np.testing.assert_allclose(delta[:, :20], 0.25 * delta[:, 20:], atol=2e-7)
    np.testing.assert_allclose(delta[:, 20:], 0.5 * srgb_to_linear(scene.rgb_srgb[:, 20:]), atol=2e-7)


def test_additive_shoulder_preserves_existing_highlight_levels():
    scene, camera = plane()
    scene.rgb_srgb[:, :20] = 254 / 255
    scene.rgb_srgb[:, 20:] = 0.8
    rig = LightingRig(ambient_strength=0, lights=(
        Light("bright", "directional", strength=100, direction=(0, 0, -1), casts_shadows=False),
    ))
    out = relight(scene, camera, LightingRig(), rig,
                  EngineSettings(operation="add", filmic_highlight_rolloff=True)).rgb_srgb
    np.testing.assert_array_equal(out[:, :20], scene.rgb_srgb[:, :20])
    assert np.all(out[:, 20:] > 0.8)
    assert np.max(out) < 1


def test_additive_specular_scale_controls_only_specular_radiance():
    scene, camera = plane()
    rig = LightingRig(ambient_strength=0, lights=(
        Light("white", "directional", direction=(0, 0, -1), casts_shadows=False),
    ))
    settings = EngineSettings(operation="add")
    on = relight(scene, camera, LightingRig(), rig, settings, return_diagnostics=True).diagnostics
    off = relight(scene, camera, LightingRig(), rig, replace(settings, specular_scale=0),
                  return_diagnostics=True).diagnostics
    assert np.max(on["specular_linear"]) > 0
    assert np.count_nonzero(off["specular_linear"]) == 0
    np.testing.assert_array_equal(on["diffuse_linear"], off["diffuse_linear"])


def test_unreliable_depth_does_not_cast_a_shadow():
    scene, camera = plane()
    scene.depth.fill(4)
    scene.depth[4:28, 18:22] = 2
    points = backproject_depth(scene.depth, camera)
    to_light = np.array([-1.1, 0, 1], np.float32) - points
    distance = np.linalg.norm(to_light, axis=-1)
    settings = EngineSettings()
    confidence = np.ones_like(scene.depth)
    solid = ray_visibility(points, scene.normals, scene.depth, camera, to_light, distance,
                           "metric", settings, depth_confidence=confidence)
    confidence[4:28, 18:22] = 0
    uncertain = ray_visibility(points, scene.normals, scene.depth, camera, to_light, distance,
                               "metric", settings, depth_confidence=confidence)
    assert solid[15, 34] < 0.5
    assert uncertain[15, 34] > 0.999


def test_penumbra_never_transfers_visibility_between_depth_layers():
    depth = np.ones((32, 32), np.float32)
    depth[:, 16:] = 2
    visibility = depth - 1
    smoothed = _pcss_penumbra_smooth(visibility, depth, np.full_like(depth, 7))
    np.testing.assert_allclose(smoothed, visibility, atol=1e-7)


def test_surface_filter_does_not_mix_values_across_a_depth_cliff():
    depth = np.ones((32, 32), np.float32)
    depth[:, 16:] = 2
    field = depth - 1
    np.testing.assert_allclose(_depth_guided_smooth(field, depth, 3), field, atol=1e-7)


def test_preview_cannot_borrow_lighting_for_an_unrepresented_surface():
    low_depth = np.ones((2, 2), np.float32)
    high_depth = np.ones((8, 8), np.float32)
    high_depth[2:4, 3:5] = 2
    high_depth[5, 5] = 0
    out = depth_guided_upsample(np.ones_like(low_depth), high_depth, low_depth)
    np.testing.assert_array_equal(out, high_depth == 1)


def test_supplied_normals_keep_local_depth_boundary_uncertainty():
    scene, camera = plane()
    scene.depth[:, 20:] = 4
    _, normals, confidence = prepare_geometry(scene, camera)
    np.testing.assert_allclose(normals, scene.normals)
    assert np.max(confidence[:, 19:21]) < 0.2
    np.testing.assert_allclose(confidence[:, [17, 22]], 1)


def test_equal_distance_lights_follow_sphere_surface_orientation():
    scene, camera = plane()
    y, x = np.indices(scene.shape, dtype=np.float32)
    rays = np.stack([(x - camera.cx) / camera.fx, (camera.cy - y) / camera.fy, np.ones_like(x)], axis=-1)
    center = np.array([0, 0, 3], np.float32)
    radius = 0.85
    a = np.sum(rays * rays, axis=-1)
    discriminant = 9 - a * (9 - radius**2)
    inside = discriminant > 0
    scene.depth = np.where(inside, (3 - np.sqrt(np.maximum(discriminant, 0))) / a, 0)
    scene.normals = np.where(inside[..., None], (scene.depth[..., None] * rays - center) / radius, (0, 0, -1)).astype(np.float32)
    scene.rgb_srgb.fill(0.4)
    source = LightingRig(ambient_strength=0.3)
    settings = EngineSettings(operation="add")
    for direction, expected, opposite in [
        ((0, -0.8, -0.6), (24, 20), (7, 20)), ((0, 0.8, -0.6), (7, 20), (24, 20)),
        ((-0.8, 0, -0.6), (16, 11), (16, 28)), ((0.8, 0, -0.6), (16, 28), (16, 11)),
        ((0, 0, -1), (16, 20), (24, 20)),
    ]:
        position = center + 2.5 * np.array(direction)
        rig = LightingRig(ambient_strength=0, lights=(
            Light("point", "point", position=tuple(position), casts_shadows=False),
        ))
        out = relight(scene, camera, source, rig, settings).rgb_srgb
        assert out[expected][0] > out[opposite][0] + 0.025
        np.testing.assert_array_equal(out[~inside], scene.rgb_srgb[~inside])


def test_fixture_recovers_known_linear_light_on_plate_with_baked_shading():
    from relight_engine.color import linear_to_srgb

    scene, camera = plane()
    shading = np.linspace(0.3, 1.5, scene.shape[0], dtype=np.float32)[:, None]
    scene.source_shading = np.broadcast_to(shading, scene.shape)
    reflectance = np.array([0.22, 0.16, 0.1], dtype=np.float32)
    plate = scene.source_shading[..., None] * reflectance
    scene.rgb_srgb = linear_to_srgb(plate)
    scene.specular_level = np.zeros(scene.shape, dtype=np.float32)
    red = LightingRig(ambient_strength=0, lights=(
        Light("red", "directional", direction=(0, 0, -1), color=(1, 0, 0), strength=0.5, casts_shadows=False),
    ))
    settings = EngineSettings(operation="add")
    result = relight(scene, camera, LightingRig(), red, settings, return_diagnostics=True)
    expected = plate + reflectance * np.array([0.5, 0, 0])
    np.testing.assert_allclose(result.diagnostics["before_tone_linear"], expected, atol=2e-6)


def test_face_proxy_reduces_baked_gradient_and_preserves_unmasked_material():
    from relight_engine.color import linear_to_srgb
    from relight_engine.composite import _fixture_reflectance

    scene, _ = plane()
    ramp = np.linspace(0.05, 0.35, scene.shape[0], dtype=np.float32)[:, None, None]
    original = np.broadcast_to(ramp, scene.rgb_srgb.shape).copy()
    scene.rgb_srgb = linear_to_srgb(original)
    mask = np.zeros(scene.shape, dtype=bool)
    mask[:, 10:30] = True
    scene.semantic_masks["face"] = mask
    estimate = _fixture_reflectance(scene, original, False)
    assert np.ptp(estimate[mask]) < 0.25 * np.ptp(original[mask])
    np.testing.assert_array_equal(estimate[~mask], original[~mask])


@pytest.mark.parametrize("depth_kind", ["relative", "metric"])
def test_portable_fixture_gives_same_diffuse_when_scene_units_change(depth_kind):
    from relight_engine.workflows import resolve_subject_fixture, target_rig_from_dict

    scene, camera = plane()
    fixture = {"kind": "point", "placement_mode": "subject_relative", "distance_scale": 2,
               "azimuth_deg": 25, "elevation_deg": -30, "casts_shadows": False}
    outputs = []
    for scale in (1, 4):
        scaled = replace(scene, depth=scene.depth * scale, depth_kind=depth_kind)
        light = resolve_subject_fixture(scaled, camera, fixture)
        rig = target_rig_from_dict({"lights": [light], "ambient_strength": 0})
        result = relight(scaled, camera, LightingRig(), rig, EngineSettings(operation="add"),
                         return_diagnostics=True)
        outputs.append(result.diagnostics["diffuse_linear"])
    np.testing.assert_allclose(*outputs, rtol=1e-5, atol=1e-7)
