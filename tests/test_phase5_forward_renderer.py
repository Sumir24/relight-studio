"""Phase 5 Experimental Forward Renderer tests."""
from __future__ import annotations

import math
import numpy as np

from relight_engine.color import apply_tone_mapping, linear_to_srgb, srgb_to_linear
from relight_engine.composite import _clean_forward_albedo
from relight_engine.contracts import (
    CameraModel,
    EngineSettings,
    Light,
    LightingRig,
    SceneBuffers,
    SkinFidelityParams,
)
from relight_engine.engine import prepare_relight_session, relight
from relight_engine.geometry import estimate_subject_bounding_sphere
from relight_engine.wavelet import atrous_decompose, compose_forward_wavelet_lock


def _make_dark_trough_scene():
    h, w = 48, 48
    cam = CameraModel(100.0, 100.0, 24.0, 24.0)
    depth = np.full((h, w), 2.2, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    albedo_lin = np.full((h, w, 3), 0.65, dtype=np.float32)
    src_shading = np.full((h, w), 0.90, dtype=np.float32)
    src_shading[:, 24:] = 0.001
    src_lin = np.clip(albedo_lin * src_shading[..., None], 0.0006, 0.98)
    scene = SceneBuffers(
        rgb_srgb=linear_to_srgb(src_lin),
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
    return scene, cam, src_rig, tgt_rig


def test_forward_beats_ratio_on_dark_trough_and_aces_agx_preserve_midgrey():
    scene, cam, src_rig, tgt_rig = _make_dark_trough_scene()
    trough_src = float(np.mean(scene.rgb_srgb[12:36, 28:44]))

    res_ratio = relight(
        scene, cam, src_rig, tgt_rig,
        EngineSettings.studio_3d(renderer_mode="ratio", skin_fidelity=SkinFidelityParams(enabled=False)),
    )
    res_fwd = relight(
        scene, cam, src_rig, tgt_rig,
        EngineSettings.studio_3d(
            renderer_mode="forward",
            tone_mapping="aces",
            skin_fidelity=SkinFidelityParams(enabled=False),
        ),
    )
    res_agx = relight(
        scene, cam, src_rig, tgt_rig,
        EngineSettings.studio_3d(
            renderer_mode="forward",
            tone_mapping="agx",
            skin_fidelity=SkinFidelityParams(enabled=False),
        ),
    )
    trough_ratio = float(np.mean(res_ratio.rgb_srgb[12:36, 28:44]))
    trough_fwd = float(np.mean(res_fwd.rgb_srgb[12:36, 28:44]))
    trough_agx = float(np.mean(res_agx.rgb_srgb[12:36, 28:44]))

    assert trough_fwd > 0.55 and trough_fwd > trough_src + 0.50
    assert trough_agx > 0.55 and trough_agx > trough_src + 0.50
    assert trough_fwd > trough_ratio + 0.30

    # ACES & AgX compress HDR spikes with highlight desaturation while anchoring ~0.18 mid-grey
    hdr = np.array([[[0.18, 0.18, 0.18], [4.0, 0.6, 0.2]]], dtype=np.float32)
    for tm in ("aces", "agx"):
        out_tm = apply_tone_mapping(hdr, tm)
        assert np.all((out_tm >= 0.0) & (out_tm <= 1.0))
        assert 0.14 <= float(out_tm[0, 0, 0]) <= 0.22
        sat_in = 1.0 - 0.2 / 4.0
        sat_out = 1.0 - float(np.min(out_tm[0, 1])) / max(float(np.max(out_tm[0, 1])), 1e-4)
        assert sat_out < sat_in  # highlight desaturation occurs


def test_forward_beats_or_tracks_light_direction_monotonically():
    h, w = 64, 64
    cam = CameraModel(100.0, 100.0, 32.0, 32.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx = (xx - 32.0) / 18.0
    ry = (32.0 - yy) / 18.0
    r2 = rx * rx + ry * ry
    sphere = r2 <= 1.0
    nz_s = -np.sqrt(np.maximum(1.0 - r2, 0.04))
    depth = np.full((h, w), 3.0, dtype=np.float32)
    depth[sphere] = 2.0 + 0.45 * nz_s[sphere]
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    normals[sphere] = np.stack([rx[sphere], ry[sphere], nz_s[sphere]], axis=-1)

    albedo = np.full((h, w, 3), 0.55, dtype=np.float32)
    # Strong opposite baked source shading on the left
    src_l = np.clip(-0.8 * normals[..., 0] + 0.25 * normals[..., 1] - 0.5 * normals[..., 2], 0.08, 1.0)
    rgb = linear_to_srgb(np.clip(srgb_to_linear(albedo) * src_l[..., None], 0.01, 0.95))
    scene = SceneBuffers(
        rgb_srgb=rgb, depth=depth, depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        normals=normals, geometry_confidence=np.ones((h, w), dtype=np.float32),
        albedo=albedo, source_shading=src_l, roughness=np.full((h, w), 0.78, dtype=np.float32),
    )
    src_rig = LightingRig(ambient_strength=0.10, lights=(Light("s", "directional", direction=(-0.8, 0.25, -0.5), strength=1.2, casts_shadows=False),))
    s_fwd = EngineSettings.studio_3d(
        renderer_mode="forward",
        tone_mapping="aces",
        skin_fidelity=SkinFidelityParams(enabled=False),
        physical_bounce=True, fixed_subject_falloff=True, bounding_sphere_light_placement=True,
    )
    s_rat = EngineSettings.studio_3d(
        renderer_mode="ratio",
        skin_fidelity=SkinFidelityParams(enabled=False),
        physical_bounce=True, fixed_subject_falloff=True, bounding_sphere_light_placement=True,
    )
    center, r_subj, _, _ = estimate_subject_bounding_sphere(scene, camera=cam)
    rel_x, rel_y = xx - 32.0, 32.0 - yy

    err_fwd, err_rat, meas_fwd = [], [], []
    for az_deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
        az = math.radians(az_deg)
        pos = (float(center[0]) + 1.35 * r_subj * math.cos(az), float(center[1]) + 1.35 * r_subj * math.sin(az), float(center[2]) - 0.65 * r_subj)
        tgt = LightingRig(ambient_strength=0.02, lights=(Light(f"k_{int(az_deg)}", "point", position=pos, strength=3.5, radius=0.15, casts_shadows=False),))
        rf = relight(scene, cam, src_rig, tgt, s_fwd)
        rr = relight(scene, cam, src_rig, tgt, s_rat)
        for res, errs, meas in ((rf, err_fwd, meas_fwd), (rr, err_rat, None)):
            lum = 0.2126 * res.rgb_srgb[..., 0] + 0.7152 * res.rgb_srgb[..., 1] + 0.0722 * res.rgb_srgb[..., 2]
            w_m = np.where(sphere, np.maximum(lum - 0.08, 0.0), 0.0)
            cx, cy = float(np.sum(w_m * rel_x) / np.sum(w_m)), float(np.sum(w_m * rel_y) / np.sum(w_m))
            ang = math.degrees(math.atan2(cy, cx)) % 360.0
            errs.append(abs(((ang - az_deg + 180.0) % 360.0) - 180.0))
            if meas is not None:
                meas.append(ang)

    assert max(err_fwd) < 20.0
    assert np.mean(err_fwd) <= np.mean(err_rat)
    assert np.all(np.diff(np.unwrap(np.radians(meas_fwd))) > 0.25)


def test_forward_albedo_cleanup_and_band01_wavelet_lock():
    """Albedo cleanup suppresses glare spikes while fine wavelet lock leaves coarse bands (2-3) from relit."""
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    alb = np.full((h, w, 3), 0.45, dtype=np.float32)
    alb[:, :32] = 0.45
    # Bleached glare spike on center patch
    blob = np.exp(-((xx - 44.0) ** 2 + (yy - 32.0) ** 2) / 14.0)
    alb_glare = np.clip(alb + 0.48 * blob[..., None], 0.0, 0.99)
    res_non_diff = (0.45 * blob)[..., None].repeat(3, axis=-1).astype(np.float32)
    src_lin = np.clip(srgb_to_linear(alb) * 0.6 + res_non_diff, 0.0, 1.0)
    sh = np.full((h, w), 0.6, dtype=np.float32)
    # Sharp texture present in source photo on left half (outside glare)
    src_lin[:, 4:24] *= (1.0 + 0.12 * np.sin(xx[:, 4:24] * 2.0)[..., None])

    scene = SceneBuffers(
        rgb_srgb=linear_to_srgb(src_lin),
        depth=np.full((h, w), 2.0, dtype=np.float32),
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        albedo=linear_to_srgb(alb_glare),
        source_shading=sh,
        non_diffuse_residual=res_non_diff,
    )
    a_clean, g_a, g_s = _clean_forward_albedo(
        scene, src_lin, srgb_to_linear(alb_glare), None, EngineSettings(),
    )
    # Center glare spike must be suppressed downward
    assert float(np.max(a_clean[28:36, 40:48])) < float(np.max(srgb_to_linear(alb_glare)[28:36, 40:48])) - 0.08

    # Coarse shading ramp in relit_lin must NOT be overwritten by flat src_lin coarse bands (levels 2-3)
    src_flat = np.full((h, w, 3), 0.25, dtype=np.float32)
    rel_ramp = np.clip(0.10 + 0.65 * (xx / float(w)), 0.05, 0.90)[..., None].repeat(3, axis=-1).astype(np.float32)
    locked = compose_forward_wavelet_lock(
        src_flat,
        rel_ramp,
        albedo_grad=np.ones((h, w), dtype=np.float32),
        shading_grad=np.zeros((h, w), dtype=np.float32),
        new_specular_mask=np.zeros((h, w), dtype=np.float32),
        new_shadow_edge_mask=np.zeros((h, w), dtype=np.float32),
        levels=4,
    )
    assert np.allclose(locked, rel_ramp, atol=0.05)


def test_forward_protected_invariance_and_post_blend_and_session():
    scene, cam, src_rig, tgt_rig = _make_dark_trough_scene()
    prot = np.zeros((48, 48), dtype=np.float32)
    prot[:12, :] = 1.0
    scene.protected_mask = prot

    cfg_pure = EngineSettings.studio_3d(
        renderer_mode="forward",
        tone_mapping="agx",
        forward_real_blend_weight=0.0,
        skin_fidelity=SkinFidelityParams(enabled=True),
    )
    cfg_blend = EngineSettings.studio_3d(
        renderer_mode="forward",
        tone_mapping="agx",
        forward_real_blend_weight=0.50,
        skin_fidelity=SkinFidelityParams(enabled=True),
    )
    r_pure = relight(scene, cam, src_rig, tgt_rig, cfg_pure)
    r_blend = relight(scene, cam, src_rig, tgt_rig, cfg_blend)

    assert float(np.max(np.abs(r_pure.rgb_srgb[prot >= 1.0] - scene.rgb_srgb[prot >= 1.0]))) < 1e-4
    # Post-render blend pulls trough toward source without altering shading math
    assert float(np.mean(r_blend.rgb_srgb[18:36, 28:44])) < float(np.mean(r_pure.rgb_srgb[18:36, 28:44]))

    sess = prepare_relight_session(scene, cam, src_rig, cfg_pure)
    r_sess = sess.render(tgt_rig, cfg_pure)
    assert r_sess.metrics["renderer_mode"] == "forward"
    assert float(np.mean(r_sess.rgb_srgb[18:36, 28:44])) > 0.55


def test_forward_skin_gate_zero_matches_flag_off():
    """In forward mode, pixels with skin_w == 0 must equal skin_fidelity.enabled=False within 1e-4."""
    h, w = 48, 64
    cam = CameraModel(90.0, 90.0, w / 2.0, h / 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - 20.0) ** 2 + (yy - 24.0) ** 2) / (11.0 ** 2)
    sphere = r2 <= 1.0
    rgb = np.full((h, w, 3), 0.25, dtype=np.float32)
    rgb[sphere] = np.array([0.58, 0.42, 0.34], dtype=np.float32)
    depth = np.full((h, w), 2.5, dtype=np.float32)
    depth[sphere] = 1.9 - 0.2 * (1.0 - r2[sphere])
    face = np.zeros((h, w), dtype=np.float32)
    face[12:36, 8:32] = 1.0
    sc = SceneBuffers(
        rgb_srgb=rgb, depth=depth, depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        albedo=rgb.copy(), semantic_masks={"face": face},
    )
    src = LightingRig(ambient_strength=0.3, lights=(Light("s", "directional", direction=(0, 0, -1), strength=0.6, casts_shadows=False),))
    tgt = LightingRig(ambient_strength=0.1, lights=(Light("k", "point", position=(-1.0, 0.2, 0.9), strength=2.6, casts_shadows=False),))
    r_off = relight(sc, cam, src, tgt, EngineSettings.studio_3d(renderer_mode="forward", tone_mapping="aces", skin_fidelity=SkinFidelityParams(enabled=False)))
    r_on = relight(sc, cam, src, tgt, EngineSettings.studio_3d(renderer_mode="forward", tone_mapping="aces", skin_fidelity=SkinFidelityParams(enabled=True)))
    from relight_engine.calibration import compute_skin_likelihood_map
    sw = compute_skin_likelihood_map(sc.rgb_srgb, sc.semantic_masks, sc.depth)
    non_skin = sw == 0.0
    assert float(np.max(np.abs(r_on.rgb_srgb[non_skin] - r_off.rgb_srgb[non_skin]))) < 1e-4
