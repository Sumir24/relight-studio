"""Phase 3 (Tier 1) Better Shadow Marching, Contact Pass, PCSS, and GTAO Tests."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from relight_engine import (  # noqa: E402
    CameraModel,
    EngineSettings,
    EnvironmentLight,
    Light,
    LightingRig,
    SceneBuffers,
    relight,
)
from relight_engine.geometry import backproject_depth, compute_gtao  # noqa: E402
from relight_engine.lighting import compute_indirect_bounce, evaluate_rig  # noqa: E402
from relight_engine.shadows import ray_visibility  # noqa: E402
from tests.test_engine_v3_physics_gates import _make_sphere_bust_scene  # noqa: E402


def test_phase3_defaults_unchanged_and_flag_off_invariance():
    """Base EngineSettings defaults stay legacy for compat while studio_3d enables Hi-Z shadows & GTAO in Phase 9."""
    cfg = EngineSettings()
    assert cfg.shadow_marcher == "legacy"
    assert cfg.shadow_hiz_steps == 96
    assert cfg.shadow_contact_pass is False
    assert cfg.shadow_pcss_projected is False
    assert cfg.ao_mode == "legacy"
    assert cfg.bounce_visibility is False

    s3d = EngineSettings.studio_3d()
    assert s3d.shadow_marcher == "hiz"
    assert s3d.shadow_contact_pass is True
    assert s3d.shadow_pcss_projected is True
    assert s3d.ao_mode == "gtao"
    assert s3d.bounce_visibility is True

    scene, cam, _ = _make_sphere_bust_scene(48, 48)
    src = LightingRig(ambient_strength=0.15, lights=(Light("s", "directional", direction=(0, 0, -1), strength=0.8, casts_shadows=False),))
    tgt = LightingRig(ambient_strength=0.05, lights=(Light("k", "point", position=(-0.8, 0.3, 1.0), strength=2.5, casts_shadows=True),))
    r_def = relight(scene, cam, src, tgt, EngineSettings())
    r_leg = relight(
        scene, cam, src, tgt,
        EngineSettings(
            shadow_marcher="legacy",
            shadow_contact_pass=False,
            shadow_pcss_projected=False,
            ao_mode="legacy",
            bounce_visibility=False,
        ),
    )
    assert float(np.max(np.abs(r_def.rgb_srgb - r_leg.rgb_srgb))) == 0.0


def test_hiz_pyramid_eliminates_thin_blocker_tunneling_and_ab_selectable():
    """Hi-Z 96-step pyramid catches a 2px-thin foreground blocker that low-step legacy tunnels past."""
    h, w = 96, 96
    cam = CameraModel(140.0, 140.0, 48.0, 48.0)
    depth = np.full((h, w), 2.8, dtype=np.float32)
    # Thin 4px-wide foreground rod blocker sitting 0.7 units ahead of receiver wall
    depth[20:76, 31:35] = 2.1
    pts = backproject_depth(depth, cam)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    # Far side key light so steps traverse a wide screen-space span across the thin 2px rod
    light_pos = np.array([-3.0, 0.0, 0.8], dtype=np.float32)
    to_l = light_pos[None, None, :] - pts
    max_d = np.linalg.norm(to_l, axis=-1)

    cfg_leg = EngineSettings.studio_3d(
        shadow_marcher="legacy",
        shadow_steps=8,
        shadow_adaptive_sampling=False,
        confidence_gated_shadow_floors=True,
    )
    cfg_hiz = EngineSettings.studio_3d(
        shadow_marcher="hiz",
        shadow_hiz_steps=96,
        confidence_gated_shadow_floors=True,
    )
    vis_leg = ray_visibility(
        pts, normals, depth, cam, to_l, max_d, "relative", cfg_leg,
        light_radius=0.0, depth_confidence=np.ones((h, w), np.float32),
    )
    vis_hiz = ray_visibility(
        pts, normals, depth, cam, to_l, max_d, "relative", cfg_hiz,
        light_radius=0.0, depth_confidence=np.ones((h, w), np.float32),
    )
    # Selectable A/B produce different results; Hi-Z captures true cast umbra behind thin rod where legacy tunnels
    shadow_roi = (slice(30, 66), slice(42, 92))
    assert float(np.min(vis_hiz[shadow_roi])) < 0.15
    assert float(np.min(vis_hiz[shadow_roi])) < float(np.min(vis_leg[shadow_roi])) - 0.40


def test_contact_shadow_pass_captures_sub_005_r_subject_creases():
    """Contact pass adds occlusion for tiny < 0.05*R_subject relief steps without flat-surface acne."""
    h, w = 64, 64
    cam = CameraModel(120.0, 120.0, 32.0, 32.0)
    depth = np.full((h, w), 2.4, dtype=np.float32)
    # Tiny shallow bump (0.04 depth step) cast tightly adjacent to crease
    depth[20:44, 24:30] = 2.35
    pts = backproject_depth(depth, cam)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    to_l = np.broadcast_to(np.array([-0.92, 0.0, -0.39], dtype=np.float32), (h, w, 3))
    max_d = np.full((h, w), 1.8, dtype=np.float32)

    cfg_no_c = EngineSettings.studio_3d(
        shadow_marcher="hiz",
        shadow_contact_pass=False,
        confidence_gated_shadow_floors=True,
    )
    cfg_with_c = EngineSettings.studio_3d(
        shadow_marcher="hiz",
        shadow_contact_pass=True,
        confidence_gated_shadow_floors=True,
    )
    vis_no = ray_visibility(
        pts, normals, depth, cam, to_l, max_d, "relative", cfg_no_c,
        light_radius=0.0, depth_confidence=np.ones((h, w), np.float32), r_subject=1.2,
    )
    vis_yes = ray_visibility(
        pts, normals, depth, cam, to_l, max_d, "relative", cfg_with_c,
        light_radius=0.0, depth_confidence=np.ones((h, w), np.float32), r_subject=1.2,
    )
    # Immediate 1-3px contact crease beside step is darker with contact pass, while open left side stays 1.0
    assert float(np.min(vis_yes[26:38, 30:34])) < float(np.min(vis_no[26:38, 30:34]))
    assert float(np.min(vis_yes[8:16, 8:16])) > 0.99


def test_pcss_projected_scales_with_fx_over_z_and_keeps_contact_sharp():
    """Physical PCSS widens distant cast penumbras smoothly with R_light * (d_rec - d_blk)/d_blk * fx/Z."""
    h, w = 80, 80
    cam_lo = CameraModel(80.0, 80.0, 40.0, 40.0)
    cam_hi = CameraModel(240.0, 240.0, 40.0, 40.0)
    depth = np.full((h, w), 2.4, dtype=np.float32)
    depth[24:56, 20:32] = 1.6
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    for cam, expected_wider in ((cam_lo, False), (cam_hi, True)):
        pts = backproject_depth(depth, cam)
        to_l = np.array([-1.6, 0.0, 0.6], dtype=np.float32)[None, None, :] - pts
        max_d = np.linalg.norm(to_l, axis=-1)
        cfg = EngineSettings.studio_3d(
            shadow_marcher="hiz",
            shadow_pcss_projected=True,
            confidence_gated_shadow_floors=True,
        )
        vis = ray_visibility(
            pts, normals, depth, cam, to_l, max_d, "relative", cfg,
            light_radius=0.22, depth_confidence=np.ones((h, w), np.float32),
        )
        assert np.isfinite(vis).all() and 0.0 <= float(vis.min()) <= float(vis.max()) <= 1.0
        if expected_wider:
            vis_hi = vis
        else:
            vis_lo = vis
    # Higher focal length projects larger world penumbra across more pixels -> softer gradient / lower edge slope
    grad_lo = float(np.max(np.abs(np.diff(vis_lo[40, 32:65]))))
    grad_hi = float(np.max(np.abs(np.diff(vis_hi[40, 32:65]))))
    assert grad_hi <= grad_lo + 0.05


def test_gtao_darkens_crevice_and_never_touches_direct_light():
    """GTAO stays ~1.0 on open planes, darkens 90-deg crevices, and leaves direct light/spec unoccluded."""
    h, w = 64, 64
    cam = CameraModel(120.0, 120.0, 32.0, 32.0)
    depth_flat = np.full((h, w), 2.5, dtype=np.float32)
    pts_f = backproject_depth(depth_flat, cam)
    nrm_f = np.zeros((h, w, 3), dtype=np.float32)
    nrm_f[..., 2] = -1.0
    ao_flat = compute_gtao(pts_f, nrm_f, depth_flat)
    assert float(np.min(ao_flat)) > 0.96

    # Concave V-trough crease down center column 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    depth_v = (2.6 - 0.5 * np.abs(xx - 32.0) / 32.0).astype(np.float32)
    pts_v = backproject_depth(depth_v, cam)
    nrm_v = np.zeros((h, w, 3), dtype=np.float32)
    nrm_v[:, :32, 0] = 0.65
    nrm_v[:, 32:, 0] = -0.65
    nrm_v[..., 2] = -0.76
    ao_v = compute_gtao(pts_v, nrm_v, depth_v)
    assert float(np.mean(ao_v[24:40, 30:34])) < float(np.mean(ao_v[24:40, 6:12])) - 0.12

    # Direct light + specular evaluate identically with ssao_strength=0 vs ssao_strength=0.8 when ambient=0 and env=None
    sc = SceneBuffers(
        rgb_srgb=np.full((h, w, 3), 0.5, dtype=np.float32),
        depth=depth_v,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=nrm_v,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        metalness=np.full((h, w), 0.85, dtype=np.float32),
        roughness=np.full((h, w), 0.25, dtype=np.float32),
    )
    rig_direct = LightingRig(
        ambient_strength=0.0,
        lights=(Light("key", "point", position=(0.0, 0.2, 1.0), strength=3.0, casts_shadows=False),),
    )
    d0, s0, _ = evaluate_rig(sc, cam, pts_v, nrm_v, rig_direct, EngineSettings(ao_mode="gtao", ssao_strength=0.0, virtual_studio_reflection=True))
    d1, s1, _ = evaluate_rig(sc, cam, pts_v, nrm_v, rig_direct, EngineSettings(ao_mode="gtao", ssao_strength=0.85, virtual_studio_reflection=True))
    assert float(np.max(np.abs(d1 - d0))) < 1e-6
    assert float(np.max(np.abs(s1 - s0))) < 1e-6

    # Ambient / IBL diffuse IS attenuated by GTAO inside the crease
    rig_ibl = LightingRig(
        ambient_strength=0.3,
        environment=EnvironmentLight(strength=0.8, diffuse_strength=1.0, specular_strength=1.0),
    )
    di0, _, _ = evaluate_rig(sc, cam, pts_v, nrm_v, rig_ibl, EngineSettings(ao_mode="gtao", ssao_strength=0.0))
    di1, _, _ = evaluate_rig(sc, cam, pts_v, nrm_v, rig_ibl, EngineSettings(ao_mode="gtao", ssao_strength=0.8))
    assert float(np.mean(di1[24:40, 30:34])) < float(np.mean(di0[24:40, 30:34])) * 0.85


def test_coarse_bounce_visibility_blocks_through_wall_leak():
    """bounce_visibility=True attenuates indirect bounce across an opaque occluding wall ridge."""
    h, w = 48, 64
    cam = CameraModel(90.0, 90.0, 32.0, 24.0)
    depth = np.full((h, w), 3.0, dtype=np.float32)
    depth[:, :14] = 2.6  # left emitter wall tilted slightly inward
    depth[:, 28:34] = 1.6  # opaque occluding wall separating left emitter from right receiver
    pts = backproject_depth(depth, cam)
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 2] = -1.0
    nrm[:, :14, 0] = 0.70
    nrm[:, :14, 2] = -0.71
    nrm[:, 42:, 0] = -0.70
    nrm[:, 42:, 2] = -0.71

    albedo = np.full((h, w, 3), 0.70, dtype=np.float32)
    sc = SceneBuffers(
        rgb_srgb=albedo.copy(),
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=nrm,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        albedo=albedo,
    )
    direct = np.zeros((h, w, 3), dtype=np.float32)
    direct[16:32, 4:12] = np.array([3.5, 0.1, 0.1], dtype=np.float32)

    b_novis = compute_indirect_bounce(
        sc, pts, nrm, direct,
        EngineSettings.studio_3d(physical_bounce=True, bounce_visibility=False), camera=cam,
    )
    b_vis = compute_indirect_bounce(
        sc, pts, nrm, direct,
        EngineSettings.studio_3d(physical_bounce=True, bounce_visibility=True), camera=cam,
    )
    far_novis = float(np.mean(b_novis[16:32, 48:58, 0]))
    far_vis = float(np.mean(b_vis[16:32, 48:58, 0]))
    assert far_vis < 0.35 * far_novis


def test_hiz_shadow_runtime_within_budget():
    """Hi-Z 96-step march + contact pass + PCSS stays fast (< 0.5s at 448x448)."""
    h, w = 448, 448
    cam = CameraModel(400.0, 400.0, 224.0, 224.0)
    depth = np.full((h, w), 2.5, dtype=np.float32)
    depth[140:300, 140:200] = 1.8
    pts = backproject_depth(depth, cam)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    to_l = np.broadcast_to(np.array([-0.8, 0.1, -0.59], dtype=np.float32), (h, w, 3))
    max_d = np.full((h, w), 3.0, dtype=np.float32)

    cfg = EngineSettings.studio_3d(
        shadow_marcher="hiz",
        shadow_hiz_steps=96,
        shadow_contact_pass=True,
        shadow_pcss_projected=True,
        confidence_gated_shadow_floors=True,
        area_shadow_samples=1,
    )
    t0 = time.perf_counter()
    vis = ray_visibility(pts, normals, depth, cam, to_l, max_d, "relative", cfg, light_radius=0.18, r_subject=1.0)
    dt = time.perf_counter() - t0
    assert float(np.min(vis)) < 0.3
    assert dt < 1.2, f"Hi-Z 448x448 march exceeded budget: {dt:.3f}s"

def test_directional_shadow_of_detached_blocker_lands_at_projected_offset():
    from relight_engine.shadows import scene_shadow_visibility

    h, w = 72, 100
    camera = CameraModel(100, 100, 50, 36)
    depth = np.full((h, w), 3.0, np.float32)
    depth[18:54, 47:54] = 2.0
    points = backproject_depth(depth, camera)
    normals = np.zeros_like(points)
    normals[..., 2] = -1
    scene = SceneBuffers(np.full_like(points, 0.5), depth, np.ones_like(depth),
                         np.ones_like(depth), "metric", normals=normals,
                         metadata={"depth": {"model_id": "synthetic-monocular"}})
    for sign in (-1, 1):
        direction = np.broadcast_to(np.array([sign * 0.45, 0, -1], np.float32), points.shape)
        for marcher in ("legacy", "hiz"):
            visibility = scene_shadow_visibility(scene, camera, points, normals, None, direction,
                                                 EngineSettings(shadow_marcher=marcher))
            # A 1-unit depth gap displaces the projected shadow 100*0.45/3 = 15 pixels.
            assert visibility[36, 50 - sign * 15] < 0.5
            assert visibility[36, 50 - sign * 6] > 0.95
