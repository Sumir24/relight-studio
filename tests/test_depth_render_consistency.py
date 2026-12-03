from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from relight_engine.adapters.depth_anything_hf import HuggingFaceDepthAnythingV2, normalize_relative_depth
from relight_engine.contracts import CameraModel, EngineSettings, Light, LightingRig
from relight_engine.engine import prepare_relight_session, relight
from relight_engine.geometry import backproject_depth, prepare_geometry, integrate_normals_with_depth_prior
from relight_engine.preview import downsample_scene_and_arrays_for_preview, depth_guided_upsample
from relight_engine.reflections import compute_screen_space_reflections
from relight_engine.scene_policy import detect_sky_horizon_mask
from relight_engine.quality import evaluate_preservation, evaluate_scene_buffers
from tests.test_engine_v3_physics_gates import _make_sphere_bust_scene
from tests.test_geometry_quality_v2 import make_scene


@pytest.mark.parametrize("near_is_high", [True, False])
def test_inverse_depth_preserves_entire_plane_including_percentile_tails(near_is_high):
    disparity = np.broadcast_to(np.linspace(0.2, 1.0, 100, dtype=np.float32), (12, 100)).copy()
    raw = 3.0 + 7.0 * disparity
    if not near_is_high:
        raw = -raw
    depth = normalize_relative_depth(raw, near_is_high=near_is_high, use_disparity_inversion=True)
    np.testing.assert_allclose(depth, 1.0 / disparity, rtol=2e-6)
    points = backproject_depth(depth, CameraModel(50, 50, 17, 5))
    fitted = np.polyval(np.polyfit(points[6, :, 0], points[6, :, 2], 1), points[6, :, 0])
    np.testing.assert_allclose(points[6, :, 2], fitted, atol=2e-6)


@pytest.mark.parametrize("conversion", ["inverse_depth", "legacy_linear"])
def test_analysis_cli_converts_and_persists_raw_depth(tmp_path, monkeypatch, conversion):
    from scripts import run_scene_analysis as runner

    raw = np.broadcast_to(np.linspace(0.2, 1.0, 24, dtype=np.float32), (16, 24)).copy()
    image = tmp_path / "input.png"
    Image.new("RGB", (24, 16), (100, 120, 140)).save(image)
    out = tmp_path / "scene"
    monkeypatch.setattr(HuggingFaceDepthAnythingV2, "predict_raw", lambda self, rgb: (raw, {"model_id": self.model_id}))
    monkeypatch.setattr(
        runner.HuggingFaceGroundedSAM2, "estimate",
        lambda self, rgb, **kwargs: SimpleNamespace(
            lightable_mask=np.ones(raw.shape, np.float32),
            protected_mask=np.zeros(raw.shape, np.float32),
            masks={}, instance_masks={}, metadata={"device": self.device_request}, detections=[],
        ),
    )
    monkeypatch.setattr(sys, "argv", [
        "run_scene_analysis", "--image", str(image), "--out", str(out),
        "--hfov", "72", "--near-is-high", "--prompts", "object",
        "--depth-conversion", conversion,
        "--segmentation-device", "cpu",
    ])
    assert runner.main() == 0
    manifest = json.loads((out / "scene_manifest.json").read_text())
    assert manifest["depth"]["hfov_deg"] == 72
    assert manifest["segmentation"]["device"] == "cpu"
    assert manifest["inference_runtime"]["segmentation_device_requested"] == "cpu"
    assert manifest["depth"]["auto_depth_bounds"] is False
    assert manifest["depth"]["conversion"].startswith(conversion)
    np.testing.assert_array_equal(np.load(out / manifest["depth"]["raw_score_artifact"]), raw)
    with np.load(out / "scene_buffers.npz") as buffers:
        expected = normalize_relative_depth(raw, near_is_high=True, use_disparity_inversion=conversion == "inverse_depth")
        np.testing.assert_allclose(buffers["depth"], expected)


def test_supplied_geometry_confidence_cannot_bypass_normal_agreement():
    scene = make_scene(confidence_value=0.45)
    scene.geometry_confidence[:] = 0.9
    camera = CameraModel(60, 60, 20, 16)
    _, _, good = prepare_geometry(scene, camera)
    scene.normals[..., 2] = 1.0
    _, _, bad = prepare_geometry(scene, camera)
    assert np.max(good) <= 0.45
    assert np.mean(bad) < 0.2 * np.mean(good)
    assert np.all(scene.geometry_confidence == 0.9)
    report = evaluate_scene_buffers(scene, camera=camera)
    assert report["geometry"]["depth_normal_consistency"]["mean_angle_deg"] > 170
    assert any("disagree with depth" in warning for warning in report["warnings"])


def test_perspective_fusion_preserves_off_axis_plane_and_camera_scale():
    h, w = 40, 60
    cam = CameraModel(42, 44, 9, 12)
    yy, xx = np.indices((h, w), dtype=np.float32)
    normal = np.array([0.45, -0.25, -1.0], np.float32)
    normal /= np.linalg.norm(normal)
    denominator = normal[0] * (xx - cam.cx) / cam.fx + normal[1] * (cam.cy - yy) / cam.fy + normal[2]
    depth = (-2.0 / denominator).astype(np.float32)
    normals = np.broadcast_to(normal, (h, w, 3)).copy()
    fused = integrate_normals_with_depth_prior(depth, normals, cam)
    np.testing.assert_allclose(fused, depth, rtol=2e-6)
    scaled = integrate_normals_with_depth_prior(depth * 10, normals, cam)
    np.testing.assert_allclose(scaled, fused * 10, rtol=2e-6)


def test_fusion_does_not_couple_occlusion_edges_or_trust_zero_confidence():
    depth = np.full((24, 32), 2.0, np.float32)
    depth[:, 16:] = 5.0
    normals = np.zeros((*depth.shape, 3), np.float32)
    normals[..., 2] = -1
    normals[:, :16, 0] = 0.5
    cam = CameraModel(50, 50, 15, 11)
    fused = integrate_normals_with_depth_prior(depth, normals, cam)
    assert np.max(np.abs(fused[:, :16] - depth[:, :16])) > 0.01
    np.testing.assert_array_equal(fused[:, 16:], depth[:, 16:])
    zero_conf = integrate_normals_with_depth_prior(depth, normals, cam, normal_confidence=np.zeros_like(depth))
    np.testing.assert_array_equal(zero_conf, depth)
    depth[:, 14:16] = 0
    invalid = integrate_normals_with_depth_prior(depth, normals, cam)
    np.testing.assert_array_equal(invalid[:, 14:16], 0)


def test_preview_geometry_keeps_surface_samples_and_pixel_centres():
    scene = make_scene()
    scene.depth[:, 17:] = 6.0
    scene.depth[:8, :8] = 0.0
    scene.depth_confidence = np.where(scene.depth == 2.0, 0.9, 0.2).astype(np.float32)
    h, w = scene.shape
    camera = CameraModel(60, 60, (w - 1) / 2, (h - 1) / 2)
    low, cam, arrays = downsample_scene_and_arrays_for_preview(
        scene, camera, 17, arrays={"depth": scene.depth, "depth_confidence": scene.depth_confidence},
    )
    assert set(np.unique(low.depth)) <= {0.0, 2.0, 6.0}
    np.testing.assert_array_equal(low.depth, arrays["depth"])
    np.testing.assert_array_equal(low.depth_confidence, arrays["depth_confidence"])
    np.testing.assert_allclose(low.depth_confidence, np.where(low.depth == 2.0, 0.9, 0.2))
    assert cam.cx == pytest.approx((low.shape[1] - 1) / 2)
    assert cam.cy == pytest.approx((low.shape[0] - 1) / 2)


def test_guided_upsampling_does_not_extrapolate_negative_border_weights():
    low = np.array([[0.0, 1.0], [0.0, 1.0]], np.float32)
    out = depth_guided_upsample(low, np.ones((8, 8), np.float32), np.ones((2, 2), np.float32))
    assert np.min(out) >= 0
    assert np.max(out) <= 1
    np.testing.assert_allclose(out[:, 0], 0, atol=1e-5)
    np.testing.assert_allclose(out[:, -1], 1, atol=1e-5)


def test_session_matches_canonical_transport_with_skin_and_changed_preview_settings():
    scene, camera, skin = _make_sphere_bust_scene()
    scene.semantic_masks["skin"] = skin.astype(np.float32)
    scene.metalness = np.full(scene.shape, 0.1, np.float32)
    scene.roughness = np.full(scene.shape, 0.2, np.float32)
    scene.subsurface = skin.astype(np.float32) * 0.7
    source = LightingRig(lights=(Light("source", "directional", direction=(-0.8, 0.2, -0.56), casts_shadows=False),))
    target = LightingRig(lights=(Light("target", "directional", direction=(0.7, 0.2, -0.68), casts_shadows=False),))
    cfg = EngineSettings(renderer_mode="intrinsic", ssss_enabled=True, ssss_transmission=True, ssr_enabled=True)
    session = prepare_relight_session(scene, camera, source, cfg, preview_max_side=32)
    for size in (32, 48, None):
        current = replace(cfg, preview_max_side=size, preview_upsample=False, normal_smooth_sigma=0.8)
        expected = relight(scene, camera, source, target, current)
        actual = session.render(target, current)
        np.testing.assert_allclose(actual.rgb_srgb, expected.rgb_srgb, atol=1e-6)
        np.testing.assert_allclose(actual.normal_map, expected.normal_map, atol=1e-6)
        assert max(actual.rgb_srgb.shape[:2]) == (size or 64)
    noop = session.render(source, cfg)
    np.testing.assert_allclose(noop.rgb_srgb, scene.rgb_srgb, atol=1e-6)


def test_ssr_misses_do_not_add_existing_environment_again():
    scene = make_scene()
    cam = CameraModel(60, 60, 20, 16)
    points = backproject_depth(scene.depth, cam)
    delta = compute_screen_space_reflections(
        scene, cam, points, scene.normals, scene.rgb_srgb,
        np.ones(scene.shape, np.float32), np.full(scene.shape, 0.1, np.float32),
        np.full(scene.shape, 0.04, np.float32), np.ones_like(scene.rgb_srgb),
        env_fallback=np.full_like(scene.rgb_srgb, 0.3), return_delta=True,
    )
    np.testing.assert_array_equal(delta, 0)
    with pytest.raises(ValueError, match="ssr_strength"):
        EngineSettings(ssr_strength=1.5).validate()


def test_render_rejects_ineffective_depth_conversion_flag():
    with pytest.raises(ValueError, match="reanalyze"):
        EngineSettings(disparity_inversion_depth=True).validate()


def test_far_field_ignores_sky_labels_and_distinguishes_invalid_depth():
    scene = make_scene()
    scene.semantic_masks = {"skyscraper": np.ones(scene.shape, np.float32)}
    np.testing.assert_array_equal(detect_sky_horizon_mask(scene), 0)
    scene.semantic_masks = {"blue_sky": np.ones(scene.shape, np.float32)}
    np.testing.assert_array_equal(detect_sky_horizon_mask(scene), 0)
    scene.depth[:] = 2
    scene.depth[0, :3] = [0, 5, 5]
    scene.depth_confidence[0, :3] = [0, 0.1, 1]
    np.testing.assert_allclose(detect_sky_horizon_mask(scene)[0, :3], [0, 0.9, 0])


def test_preservation_report_detects_missing_or_misaligned_alpha():
    scene = make_scene()
    scene.alpha_mask = np.full(scene.shape, 0.5, np.float32)
    assert evaluate_preservation(scene, scene.rgb_srgb)["alpha_preserved"] is False
    assert evaluate_preservation(scene, scene.rgb_srgb, target_alpha=np.ones((1, 1)))["alpha_preserved"] is False
    assert evaluate_preservation(scene, scene.rgb_srgb, target_alpha=scene.alpha_mask)["alpha_preserved"] is True
