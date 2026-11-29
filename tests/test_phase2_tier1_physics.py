"""Phase 2 (Tier 1) Physics Fixes Unit & Invariance Tests."""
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
    relight,
)
from relight_engine.adapters.depth_anything_hf import (  # noqa: E402
    estimate_depth_bounds_from_disparity,
    normalize_relative_depth,
)
from relight_engine.geometry import (  # noqa: E402
    backproject_depth,
    estimate_normals,
    estimate_subject_bounding_sphere,
    extract_micro_normal_bump,
    place_point_light_at_uv,
    place_studio_light,
)
from relight_engine.lighting import _area_samples, compute_indirect_bounce  # noqa: E402
from relight_engine.shadows import ray_visibility  # noqa: E402
from tests.test_engine_v3_physics_gates import _make_sphere_bust_scene  # noqa: E402


def test_phase2_flags_default_false_and_match_baseline_invariance():
    """Base EngineSettings defaults stay legacy-off for compat while studio_3d enables Phase 2 physics in Phase 9."""
    cfg = EngineSettings()
    assert cfg.physical_bounce is False
    assert cfg.fixed_subject_falloff is False
    assert cfg.bounding_sphere_light_placement is False
    assert cfg.micro_normal_bump == 0.0
    assert cfg.micro_bump_edge_halftone_suppress is False
    assert cfg.area_light_min_samples == 0
    assert cfg.area_light_jitter is False
    assert cfg.disparity_inversion_depth is False
    assert cfg.confidence_gated_shadow_floors is False

    s3d = EngineSettings.studio_3d()
    assert s3d.physical_bounce is True
    assert s3d.fixed_subject_falloff is True
    assert s3d.bounding_sphere_light_placement is True
    assert s3d.confidence_gated_shadow_floors is True

    scene, cam, _ = _make_sphere_bust_scene(48, 48)
    src = LightingRig(ambient_strength=0.15, lights=(Light("s", "directional", direction=(0, 0, -1), strength=0.8, casts_shadows=False),))
    tgt = LightingRig(ambient_strength=0.05, lights=(Light("k", "point", position=(-0.8, 0.3, 1.0), strength=2.5, casts_shadows=True),))
    r1 = relight(scene, cam, src, tgt, EngineSettings())
    r2 = relight(
        scene, cam, src, tgt,
        EngineSettings(
            physical_bounce=False,
            fixed_subject_falloff=False,
            bounding_sphere_light_placement=False,
            micro_bump_edge_halftone_suppress=False,
            area_light_min_samples=0,
            area_light_jitter=False,
            disparity_inversion_depth=False,
            confidence_gated_shadow_floors=False,
        ),
    )
    assert float(np.max(np.abs(r1.rgb_srgb - r2.rgb_srgb))) == 0.0


def test_disparity_inversion_synthetic_plane_and_sphere():
    """Verify sign conventions and geometric accuracy on synthetic slanted plane and sphere."""
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 1. Slanted plane in camera Z: Z(x) = 1 / (a * u + b), so true disparity 1/Z is affine in xx!
    u = xx / float(w - 1)
    z_near_true, z_far_true = 1.2, 4.8
    b_true = 1.0 / z_far_true
    a_true = (1.0 / z_near_true) - b_true
    z_plane_true = 1.0 / (a_true * u + b_true)
    raw_disp_near_high = 2.0 + 8.0 * (1.0 / z_plane_true)  # higher = closer (Depth-Anything polarity)
    raw_disp_far_high = -raw_disp_near_high  # higher = farther

    z_inv_nh = normalize_relative_depth(
        raw_disp_near_high, near_is_high=True,
        near_value=z_near_true, far_value=z_far_true,
        use_disparity_inversion=True,
    )
    z_inv_fh = normalize_relative_depth(
        raw_disp_far_high, near_is_high=False,
        near_value=z_near_true, far_value=z_far_true,
        use_disparity_inversion=True,
    )
    # Sign convention check: near_is_high maps high raw score -> small Z; far_is_high -> identical Z
    assert float(z_inv_nh[:, -1].mean()) < float(z_inv_nh[:, 0].mean())
    assert np.allclose(z_inv_nh, z_inv_fh, atol=1e-4)

    # Slanted plane curvature check: d^2(1/Z)/du^2 is ~0 while legacy linear (1 - unit) is strongly curved in 3D space
    # Compute 3D backprojected X, Z linearity along central scanline: on a true plane Z(X) = m*X + c.
    cam = CameraModel(120.0, 120.0, w / 2.0, h / 2.0)
    pts_inv = backproject_depth(z_inv_nh, cam)
    x_inv = pts_inv[24, 4:-4, 0]
    z_inv = pts_inv[24, 4:-4, 2]
    poly_inv = np.polyfit(x_inv, z_inv, deg=1)
    plane_rms_inv = float(np.sqrt(np.mean((z_inv - np.polyval(poly_inv, x_inv)) ** 2)))

    z_lin = normalize_relative_depth(
        raw_disp_near_high, near_is_high=True, near_value=z_near_true, far_value=z_far_true, use_disparity_inversion=False
    )
    pts_lin = backproject_depth(z_lin, cam)
    x_lin = pts_lin[24, 4:-4, 0]
    z_lin_v = pts_lin[24, 4:-4, 2]
    poly_lin = np.polyfit(x_lin, z_lin_v, deg=1)
    plane_rms_lin = float(np.sqrt(np.mean((z_lin_v - np.polyval(poly_lin, x_lin)) ** 2)))
    assert plane_rms_inv < 0.02 and plane_rms_inv < 0.1 * plane_rms_lin

    # 2. Synthetic sphere: near nose tip smaller Z than edges, monotonic radial curve, bounds estimated from FOV + fg/bg
    r2 = ((xx - 32.0) / 14.0) ** 2 + ((yy - 24.0) / 14.0) ** 2
    sph = r2 <= 1.0
    z_sph_true = np.full((h, w), 4.0, dtype=np.float32)
    z_sph_true[sph] = 2.2 - 0.6 * np.sqrt(np.maximum(1.0 - r2[sph], 0.0))
    raw_sph_disp = 1.0 / z_sph_true
    z_sph_inv = normalize_relative_depth(
        raw_sph_disp, near_is_high=True,
        use_disparity_inversion=True, hfov_deg=55.0,
        subject_mask=sph.astype(np.float32), auto_depth_bounds=True,
    )
    assert float(z_sph_inv[24, 32]) < float(z_sph_inv[24, 20]) < float(z_sph_inv[2, 2])
    zn, zf = estimate_depth_bounds_from_disparity(np.where(sph, 0.9, 0.1), hfov_deg=55.0, subject_mask=sph.astype(np.float32))
    assert 0.5 < zn < zf


def test_bounding_sphere_placement_and_axis_offset():
    """place_studio_light and place_point_light_at_uv enforce (C, R_subject) orbit and min camera-axis offset."""
    scene, cam, _ = _make_sphere_bust_scene(64, 64)
    center, r_subj, _, _ = estimate_subject_bounding_sphere(scene, camera=cam)

    # Dead-on camera axis (az=0, el=0) must be pushed off-axis by >= 20 deg when min_axis_offset_deg=20
    pos, aim = place_studio_light(
        scene, cam, azimuth_deg=0.0, elevation_deg=0.0, distance_scale=1.5,
        use_bounding_sphere=True, min_axis_offset_deg=20.0,
    )
    to_l = np.asarray(pos, dtype=np.float64) - center
    dist = float(np.linalg.norm(to_l))
    assert math.isclose(dist, 1.5 * r_subj, rel_tol=0.05)
    cos_cam = float(np.clip(np.dot(to_l / dist, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))
    ang_deg = math.degrees(math.acos(cos_cam))
    assert ang_deg >= 19.5

    # UV near dead center (0.5, 0.5) also respects min angular offset and stays in front of center
    pos_uv = place_point_light_at_uv(
        scene, cam, 0.5, 0.5, distance_scale=1.6,
        use_bounding_sphere=True, min_axis_offset_deg=20.0,
    )
    to_uv = np.asarray(pos_uv, dtype=np.float64) - center
    dist_uv = float(np.linalg.norm(to_uv))
    ang_uv = math.degrees(math.acos(float(np.clip(np.dot(to_uv / dist_uv, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))))
    assert ang_uv >= 19.5
    assert pos_uv[2] < float(center[2])


def test_micro_bump_edge_and_halftone_modulation():
    """Enabled edge/halftone suppression dampens albedo borders and periodic halftones without crushing grain."""
    h, w = 64, 64
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Periodic halftone screen (period ~4px)
    halftone = (0.5 + 0.35 * np.sin(2.0 * np.pi * xx / 4.0) * np.sin(2.0 * np.pi * yy / 4.0)).astype(np.float32)
    rgb_ht = np.repeat(halftone[..., None], 3, axis=-1)
    n_ht_legacy = extract_micro_normal_bump(normals, rgb_ht, strength=0.25, edge_halftone_suppress=False)
    n_ht_sup = extract_micro_normal_bump(normals, rgb_ht, strength=0.25, edge_halftone_suppress=True)
    dev_ht_legacy = float(np.mean(np.linalg.norm(n_ht_legacy[..., :2], axis=-1)))
    dev_ht_sup = float(np.mean(np.linalg.norm(n_ht_sup[..., :2], axis=-1)))
    assert dev_ht_sup < 0.25 * dev_ht_legacy

    # Sharp albedo edge
    rgb_edge = np.full((h, w, 3), 0.2, dtype=np.float32)
    rgb_edge[:, 32:] = 0.85
    n_ed_legacy = extract_micro_normal_bump(normals, rgb_edge, strength=0.25, edge_halftone_suppress=False)
    n_ed_sup = extract_micro_normal_bump(normals, rgb_edge, strength=0.25, albedo=rgb_edge, edge_halftone_suppress=True)
    seam_legacy = float(np.max(np.linalg.norm(n_ed_legacy[:, 29:35, :2], axis=-1)))
    seam_sup = float(np.max(np.linalg.norm(n_ed_sup[:, 29:35, :2], axis=-1)))
    assert seam_sup < 0.35 * seam_legacy


def test_area_light_min_samples_and_jitter():
    """Raised area_light_min_samples and stratified jitter distribute softbox emitter samples."""
    lt = Light("softbox", "area", position=(0.0, 0.0, 1.0), area_size=(1.0, 1.0), samples=4)
    pts_base = _area_samples(lt)
    pts_jitter = _area_samples(lt, min_samples=16, jitter=True)
    assert len(pts_base) == 4
    assert len(pts_jitter) == 16
    arr = np.stack(pts_jitter, axis=0)
    assert float(np.std(arr[:, 0])) > 0.20 and float(np.std(arr[:, 1])) > 0.20


def test_confidence_gated_shadow_floors_and_zero_speckle():
    """Confidence-gated floors allow true umbra on confident pixels and soften low-confidence rims without acne."""
    h, w = 64, 64
    cam = CameraModel(100.0, 100.0, 32.0, 32.0)
    depth = np.full((h, w), 2.0, dtype=np.float32)
    depth[18:42, 18:28] = 1.4
    pts = backproject_depth(depth, cam)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    light_pos = np.array([-1.6, 0.0, 0.7], dtype=np.float32)
    to_l = light_pos[None, None, :] - pts
    max_d = np.linalg.norm(to_l, axis=-1)

    cfg = EngineSettings.studio_3d(confidence_gated_shadow_floors=True)
    org = np.ones((h, w), dtype=np.float32)

    vis_hi_conf = ray_visibility(
        pts, normals, depth, cam, to_l, max_d, "relative", cfg, light_radius=0.18,
        depth_confidence=np.ones((h, w), dtype=np.float32), organic_receiver_mask=org,
    )
    vis_lo_conf = ray_visibility(
        pts, normals, depth, cam, to_l, max_d, "relative", cfg, light_radius=0.18,
        depth_confidence=np.full((h, w), 0.35, dtype=np.float32), organic_receiver_mask=org,
    )
    assert float(np.min(vis_hi_conf[22:38, 29:64])) < 0.20
    assert float(np.min(vis_lo_conf[22:38, 29:64])) > float(np.min(vis_hi_conf[22:38, 29:64]))
    # Lit flat background well away from shadow must stay completely acne/speckle-free
    assert float(np.min(vis_hi_conf[4:14, 4:14])) > 0.99
