"""Phase 0 v3 Engine Physics & Invariance Gate Tests.

Written before any engine changes. Tests 1-5 intentionally expose the current
engine's physical defects and are expected to FAIL on the unmodified codebase,
turning green as Phases 2-5 land. Tests 6-7 guard invariance contracts.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from relight_engine import (  # noqa: E402
    CameraModel,
    EngineSettings,
    Light,
    LightingRig,
    SceneBuffers,
    SkinFidelityParams,
    compute_skin_likelihood_map,
    relight,
)
from relight_engine.color import linear_to_srgb  # noqa: E402
from relight_engine.geometry import backproject_depth, estimate_normals, estimate_subject_bounding_sphere  # noqa: E402
from relight_engine.lighting import compute_indirect_bounce, evaluate_rig  # noqa: E402


def _make_sphere_bust_scene(
    h: int = 64,
    w: int = 64,
    *,
    baked_light_dir: tuple[float, float, float] = (-0.82, 0.25, -0.51),
) -> tuple[SceneBuffers, CameraModel, np.ndarray]:
    """Curved bust with baked asymmetric illumination (bright left, dark right)."""
    cam = CameraModel(120.0, 120.0, w / 2.0, h / 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - w / 2.0) / 20.0
    dy = (h / 2.0 - yy) / 20.0
    r2 = dx * dx + dy * dy
    sphere = r2 <= 1.0

    depth = np.full((h, w), 3.2, dtype=np.float32)
    depth[sphere] = 2.0 - 0.45 * np.sqrt(np.maximum(1.0 - r2[sphere], 0.0))

    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    normals[sphere, 0] = dx[sphere] * 0.92
    normals[sphere, 1] = dy[sphere] * 0.92
    normals[sphere, 2] = -np.sqrt(np.maximum(1.0 - normals[sphere, 0] ** 2 - normals[sphere, 1] ** 2, 0.06))
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)

    albedo_lin = np.full((h, w, 3), 0.55, dtype=np.float32)
    ld = np.asarray(baked_light_dir, dtype=np.float32)
    ld /= np.linalg.norm(ld)
    ndotl = np.clip(np.sum(normals * ld[None, None, :], axis=-1), 0.0, 1.0)
    baked_sh = 0.03 + 1.35 * ndotl
    # Strong baked-in specular on the old-key side, near-zero trough on opposite flank.
    src_lin = np.clip(albedo_lin * baked_sh[..., None], 0.005, 0.98)
    rgb_srgb = linear_to_srgb(src_lin)

    scene = SceneBuffers(
        rgb_srgb=rgb_srgb,
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        albedo=linear_to_srgb(albedo_lin),
        source_shading=baked_sh.astype(np.float32),
    )
    return scene, cam, sphere


def test_light_direction_tracking():
    """Sweeping a light 360 deg around a bust rotates the added-radiance centroid monotonically."""
    scene, cam, sphere = _make_sphere_bust_scene(64, 64)
    src_rig = LightingRig(
        ambient_strength=0.10,
        lights=(Light("old_key", "directional", direction=(-0.82, 0.25, -0.51), strength=1.2, casts_shadows=False),),
    )
    settings = EngineSettings.studio_3d(
        skin_fidelity=SkinFidelityParams(enabled=False),
        physical_bounce=True,
        fixed_subject_falloff=True,
        bounding_sphere_light_placement=True,
    )
    center, r_subj, _, _ = estimate_subject_bounding_sphere(scene, camera=cam)

    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    rel_x = xx - 32.0
    rel_y = 32.0 - yy  # +Y is up

    azimuths_deg = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    measured_angles: list[float] = []
    angular_errors: list[float] = []

    for az_deg in azimuths_deg:
        az = math.radians(az_deg)
        # Orbit the subject bounding sphere (C, R_subject) at normalized radius r / R_subject = 1.35.
        pos = (
            float(center[0]) + 1.35 * r_subj * math.cos(az),
            float(center[1]) + 1.35 * r_subj * math.sin(az),
            float(center[2]) - 0.65 * r_subj,
        )
        tgt_rig = LightingRig(
            ambient_strength=0.02,
            lights=(
                Light(
                    f"key_{int(az_deg)}",
                    "point",
                    position=pos,
                    color=(1.0, 0.95, 0.90),
                    strength=3.5,
                    radius=0.15,
                    casts_shadows=False,
                ),
            ),
        )
        res = relight(scene, cam, src_rig, tgt_rig, settings)
        # Measure where absolute lit radiance sits on the bust (above ambient floor)
        rel_lum = 0.2126 * res.rgb_srgb[..., 0] + 0.7152 * res.rgb_srgb[..., 1] + 0.0722 * res.rgb_srgb[..., 2]
        src_lum = 0.2126 * scene.rgb_srgb[..., 0] + 0.7152 * scene.rgb_srgb[..., 1] + 0.0722 * scene.rgb_srgb[..., 2]
        # Radiance above a dark floor + added delta on the newly lit side
        w_map = np.where(sphere, np.maximum(rel_lum - 0.15, 0.0) + 1.5 * np.maximum(rel_lum - src_lum, 0.0), 0.0)
        total_w = float(np.sum(w_map))
        assert total_w > 1e-4, f"Zero lit radiance at az={az_deg}"
        cx = float(np.sum(w_map * rel_x) / total_w)
        cy = float(np.sum(w_map * rel_y) / total_w)
        ang = math.degrees(math.atan2(cy, cx)) % 360.0
        err = ((ang - az_deg + 180.0) % 360.0) - 180.0
        measured_angles.append(ang)
        angular_errors.append(abs(err))

    assert max(angular_errors) < 35.0, (
        f"Lit radiance centroid failed to track light azimuth: measured={measured_angles}, errors={angular_errors}"
    )
    unwrapped = np.unwrap(np.radians(measured_angles))
    diffs = np.diff(unwrapped)
    assert np.all(diffs > 0.15), f"Measured azimuth did not rotate monotonically: {measured_angles}"


def test_dark_trough_illumination():
    """A dark shadowed region with real surface albedo must brighten strongly when lit directly."""
    h, w = 48, 48
    cam = CameraModel(100.0, 100.0, 24.0, 24.0)
    depth = np.full((h, w), 2.2, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    # Medium-bright surface (0.65 linear albedo) where right half is in a deep black shadow trough.
    # Ratio multiplication (`0.0008 * gain`) leaves the trough dim/gray instead of revealing lit 0.65 albedo.
    albedo_lin = np.full((h, w, 3), 0.65, dtype=np.float32)
    src_shading = np.full((h, w), 0.90, dtype=np.float32)
    src_shading[:, 24:] = 0.001  # deep black shadow trough on right half (rgb_srgb ~ 0.008)
    src_lin = np.clip(albedo_lin * src_shading[..., None], 0.0006, 0.98)
    rgb_srgb = linear_to_srgb(src_lin)

    scene = SceneBuffers(
        rgb_srgb=rgb_srgb,
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        albedo=linear_to_srgb(albedo_lin),
        source_shading=src_shading,
        roughness=np.full((h, w), 0.85, dtype=np.float32),
    )
    src_rig = LightingRig(
        ambient_strength=0.15,
        lights=(Light("old_left", "directional", direction=(-0.7, 0.1, -0.7), strength=1.0, casts_shadows=False),),
    )
    tgt_rig = LightingRig(
        ambient_strength=0.04,
        lights=(
            Light(
                "new_right",
                "point",
                position=(0.45, 0.0, 1.0),
                color=(1.0, 0.95, 0.90),
                strength=3.2,
                radius=0.15,
                casts_shadows=False,
            ),
        ),
    )
    settings = EngineSettings.studio_3d(skin_fidelity=SkinFidelityParams(enabled=False))
    res = relight(scene, cam, src_rig, tgt_rig, settings)

    trough_src = float(np.mean(scene.rgb_srgb[12:36, 28:44]))
    trough_relit = float(np.mean(res.rgb_srgb[12:36, 28:44]))
    assert trough_relit > 0.55 and trough_relit > trough_src + 0.50, (
        f"Dark trough stayed dead (painted/multiplied): src={trough_src:.4f}, relit={trough_relit:.4f}"
    )


def test_shadow_integrity():
    """Cast-shadow umbra must reach visibility < 0.20 even when light.radius >= 0.15."""
    h, w = 64, 64
    cam = CameraModel(100.0, 100.0, 32.0, 32.0)
    # Foreground organic/subsurface relief block at Z=1.35 in front of receiver surface at Z=1.95
    depth = np.full((h, w), 1.95, dtype=np.float32)
    depth[18:42, 18:28] = 1.35  # tall ridge / nose-like foreground occluder
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    subsurface = np.full((h, w), 0.35, dtype=np.float32)
    skin_mask = np.ones((h, w), dtype=np.float32)
    rgb = np.full((h, w, 3), 0.52, dtype=np.float32)
    scene = SceneBuffers(
        rgb_srgb=rgb,
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        subsurface=subsurface,
        semantic_masks={"face": skin_mask},
    )
    src_rig = LightingRig(ambient_strength=0.35, lights=(Light("src", "directional", direction=(0, 0, -1), strength=0.6, casts_shadows=False),))
    tgt_rig = LightingRig(
        ambient_strength=0.05,
        lights=(
            Light(
                "side_key",
                "point",
                # At receiver Z=1.95, the ray through the block center lands near x=36.
                position=(-0.35, 0.0, 0.7),
                strength=3.0,
                radius=0.18,
                casts_shadows=True,
            ),
        ),
    )
    res = relight(
        scene, cam, src_rig, tgt_rig,
        EngineSettings.studio_3d(confidence_gated_shadow_floors=True),
    )
    umbra_min = float(np.min(res.shadow_visibility[22:38, 29:44]))
    assert umbra_min < 0.20, f"Cast-shadow umbra clamped above 0.20 (min vis={umbra_min:.4f})"


def test_inverse_square_falloff():
    """In relative mode, doubling point-light distance must drop irradiance by ~4x (+/-15%)."""
    h, w = 32, 32
    cam = CameraModel(100.0, 100.0, 16.0, 16.0)
    depth = np.full((h, w), 3.0, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    scene = SceneBuffers(
        rgb_srgb=np.full((h, w, 3), 0.5, dtype=np.float32),
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
    )
    pts = backproject_depth(depth, cam)
    settings = EngineSettings(fixed_subject_falloff=True)

    rig_d2 = LightingRig(
        ambient_strength=0.0,
        lights=(Light("near", "point", position=(0.0, 0.0, 1.0), strength=4.0, casts_shadows=False),),
    )
    rig_d4 = LightingRig(
        ambient_strength=0.0,
        lights=(Light("far", "point", position=(0.0, 0.0, -1.0), strength=4.0, casts_shadows=False),),
    )
    d_near, _, _ = evaluate_rig(scene, cam, pts, normals, rig_d2, settings)
    d_far, _, _ = evaluate_rig(scene, cam, pts, normals, rig_d4, settings)
    ratio = float(d_near[16, 16, 0]) / max(float(d_far[16, 16, 0]), 1e-8)
    assert 3.4 <= ratio <= 4.6, f"Expected ~4.0x inverse-square drop, got {ratio:.3f}x"


def test_bounce_locality():
    """Colored indirect bounce must decay with distance rather than lifting the entire frame."""
    h, w = 64, 96
    cam = CameraModel(120.0, 120.0, w / 2.0, h / 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 3D concave alcove corner: angled left emitter wall (cols 0..15) faces the adjacent receiver & far wall.
    depth = np.full((h, w), 3.0, dtype=np.float32)
    left_wall = xx < 16.0
    depth[left_wall] = 3.0 - 0.08 * (16.0 - xx[left_wall])
    pts = backproject_depth(depth, cam)
    normals, _ = estimate_normals(pts, depth, np.ones((h, w), dtype=np.float32))

    albedo = np.full((h, w, 3), 0.60, dtype=np.float32)
    scene = SceneBuffers(
        rgb_srgb=albedo.copy(),
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        albedo=albedo,
    )
    direct = np.zeros((h, w, 3), dtype=np.float32)
    direct[24:40, 4:14] = np.array([4.0, 0.15, 0.15], dtype=np.float32)  # localized bright red emitter

    bounce = compute_indirect_bounce(
        scene, pts, normals, direct, EngineSettings.studio_3d(physical_bounce=True), camera=cam,
    )
    near_red = float(np.mean(bounce[28:36, 18:24, 0]))
    far_red = float(np.mean(bounce[28:36, 80:88, 0]))
    locality_ratio = near_red / max(far_red, 1e-6)
    assert locality_ratio >= 4.0, (
        f"Indirect bounce failed locality check (uniform wash): near={near_red:.4f}, far={far_red:.4f}, ratio={locality_ratio:.2f}"
    )


def test_noop_relight_identity():
    """Target rig identical to source rig must return input within 1e-4."""
    scene, cam, _ = _make_sphere_bust_scene(48, 48)
    src_rig = LightingRig(
        ambient_strength=0.25,
        lights=(Light("k", "directional", direction=(-0.5, 0.3, -0.8), strength=1.2, casts_shadows=False),),
    )
    for mode in ("ratio", "intrinsic"):
        cfg = EngineSettings.studio_3d(renderer_mode=mode)
        res = relight(scene, cam, src_rig, src_rig, cfg)
        max_diff = float(np.max(np.abs(res.rgb_srgb - scene.rgb_srgb)))
        assert max_diff < 1e-4, f"No-op relight drifted in {mode} mode: max_diff={max_diff}"


def test_non_affected_pixels_identical():
    """Protected pixels and zero-gate skin pixels must equal flag-off / source output (< 1e-4)."""
    scene, cam, sphere = _make_sphere_bust_scene(48, 48)
    # Protect right half explicitly
    prot = np.zeros((48, 48), dtype=np.float32)
    prot[:, 24:] = 1.0
    scene.protected_mask = prot

    src_rig = LightingRig(
        ambient_strength=0.25,
        lights=(Light("src", "directional", direction=(0.0, 0.0, -1.0), strength=1.0, casts_shadows=False),),
    )
    tgt_rig = LightingRig(
        ambient_strength=0.10,
        lights=(Light("tgt", "point", position=(-1.2, 0.2, 1.0), color=(1.0, 0.3, 0.2), strength=3.0, casts_shadows=True),),
    )

    s_off = EngineSettings.studio_3d(skin_fidelity=SkinFidelityParams(enabled=False))
    s_on = EngineSettings.studio_3d(skin_fidelity=SkinFidelityParams(enabled=True))
    res_off = relight(scene, cam, src_rig, tgt_rig, s_off)
    res_on = relight(scene, cam, src_rig, tgt_rig, s_on)

    # Protected half must stay identical to source image
    prot_diff = float(np.max(np.abs(res_on.rgb_srgb[prot >= 1.0] - scene.rgb_srgb[prot >= 1.0])))
    assert prot_diff < 1e-4, f"Protected pixels mutated: {prot_diff}"

    # Zero skin_w pixels must match flag-off render
    sw = compute_skin_likelihood_map(scene.rgb_srgb, scene.semantic_masks, scene.depth)
    non_skin = sw == 0.0
    gate_diff = float(np.max(np.abs(res_on.rgb_srgb[non_skin] - res_off.rgb_srgb[non_skin])))
    assert gate_diff < 1e-4, f"Zero-gate pixels differed from flag-off render: {gate_diff}"
