"""Phase 6 tests: Burley SSSS, thin-object transmission, Hi-Z SSR, Burley diffuse, Kulla-Conty, Specular AA, and textured conductor calibration."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from relight_engine.calibration import calibrate_conductor_from_appearance
from relight_engine.contracts import CameraModel, EngineSettings, Light, LightingRig, SceneBuffers
from relight_engine.engine import relight
from relight_engine.lighting import (
    _burley_diffuse_factor,
    _ggx_specular,
    _kulla_conty_compensation,
    _sample_kc_e,
    _specular_aa_roughness,
)
from relight_engine.reflections import compute_screen_space_reflections
from relight_engine.subsurface import compute_burley_ssss, compute_ssss_transmission


def _make_sphere_normals_depth(h: int = 96, w: int = 96):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, rad = w * 0.5, h * 0.5, min(h, w) * 0.34
    nx = (xx - cx) / rad
    ny = -(yy - cy) / rad
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    nz = np.sqrt(np.maximum(1.0 - r2, 0.0))
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    normals[inside, 0] = nx[inside]
    normals[inside, 1] = ny[inside]
    normals[inside, 2] = -nz[inside]
    depth = np.full((h, w), 3.0, dtype=np.float32)
    depth[inside] = 2.0 - 0.45 * nz[inside]
    return depth, normals, inside


def test_burley_ssss_red_bleed_exceeds_blue_without_highlight_blowout():
    h, w = 96, 96
    depth, normals, inside = _make_sphere_normals_depth(h, w)
    cam = CameraModel(fx=120.0, fy=120.0, cx=w * 0.5, cy=h * 0.5)

    # Strong side light from -X so x > cx lies across the N.L = 0 shadow terminator.
    ldir = np.array([-1.0, 0.0, -0.15], dtype=np.float32)
    ldir /= np.linalg.norm(ldir)
    ndotl = np.clip(np.sum(normals * ldir[None, None, :], axis=-1), 0.0, 1.0)
    irrad = np.repeat(ndotl[..., None], 3, axis=-1).astype(np.float32)

    subsurface = np.where(inside, 0.70, 0.0).astype(np.float32)
    sss_out = compute_burley_ssss(irrad, depth, subsurface, r_subject=0.45, camera=cam)

    # 1. Just past the terminator (inside sphere, ndotl == 0, adjacent to lit half), red scatter > green > blue.
    term_band = inside & (ndotl == 0.0) & (np.arange(w)[None, :] >= w // 2) & (np.arange(w)[None, :] <= w // 2 + 8)
    assert np.any(term_band)
    assert float(np.mean(sss_out[term_band, 0])) > float(np.mean(sss_out[term_band, 1]))
    assert float(np.mean(sss_out[term_band, 1])) > float(np.mean(sss_out[term_band, 2])) > 0.0
    assert float(np.mean(sss_out[term_band, 0])) > 2.0 * float(np.mean(sss_out[term_band, 2]))
    assert float(np.mean(sss_out[term_band, 0])) > 5e-4

    # 2. Lit highlight peak is never blown out above input peak.
    assert float(np.max(sss_out)) <= float(np.max(irrad)) + 1e-4

    # 3. Pixels with subsurface == 0 outside sphere remain bit-identical.
    assert float(np.max(np.abs(sss_out[~inside] - irrad[~inside]))) == 0.0


def test_ssss_thin_object_transmission_along_neg_normal():
    h, w = 96, 96
    depth = np.full((h, w), 4.0, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    # Thin foreground ear/fin strip tilted right (+X/-Z) with immediate background jump along -N.
    thin_strip = np.zeros((h, w), dtype=bool)
    thin_strip[32:64, 18:22] = True
    depth[thin_strip] = 1.6
    normals[thin_strip, 0] = -0.75
    normals[thin_strip, 2] = -0.66

    # Thick wide central torso with the same tilted normal orientation near its left pixels.
    thick_block = np.zeros((h, w), dtype=bool)
    thick_block[20:76, 48:86] = True
    depth[thick_block] = 1.6
    normals[thick_block, 0] = -0.75
    normals[thick_block, 2] = -0.66

    rgb = np.full((h, w, 3), 0.25, dtype=np.float32)
    subsurface = np.where(thin_strip | thick_block, 0.65, 0.0).astype(np.float32)
    sc = SceneBuffers(
        rgb_srgb=rgb,
        depth=depth,
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        normals=normals,
        subsurface=subsurface,
    )
    cam = CameraModel(fx=120.0, fy=120.0, cx=w * 0.5, cy=h * 0.5)
    from relight_engine.geometry import backproject_depth
    pts = backproject_depth(depth, cam)

    # Light sits behind the tilted surface (positive +X direction -> -N . L > 0).
    rig = LightingRig(
        lights=[Light(name="back_rim", kind="directional", strength=2.0, color=(1.0, 1.0, 1.0), direction=(0.8, 0.0, 0.6))],
        ambient_strength=0.05,
    )
    settings = EngineSettings(ssss_transmission=True, ssss_transmission_strength=0.6)
    trans = compute_ssss_transmission(sc, cam, pts, normals, rig, subsurface, settings, r_subject=0.6)

    thin_r = float(np.mean(trans[thin_strip, 0]))
    thin_b = float(np.mean(trans[thin_strip, 2]))
    thick_interior_r = float(np.mean(trans[35:60, 52:66, 0]))
    assert thin_r > 0.15
    assert thin_r > thin_b * 4.0
    assert thin_r > thick_interior_r * 3.0
    assert float(np.max(np.abs(trans[subsurface == 0.0]))) == 0.0


def test_ssr_traces_hiz_and_reflects_scene_with_dome_fallback():
    h, w = 96, 96
    depth = np.full((h, w), 3.0, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    # Mirror vertical tilted metallic strip on the right facing left (-X) toward a bright red wall on the left.
    mirror = np.zeros((h, w), dtype=bool)
    mirror[24:72, 62:78] = True
    depth[mirror] = 2.0
    normals[mirror, 0] = -0.58
    normals[mirror, 2] = -0.81

    # Bright warm red illuminated emitter surface on the left at closer Z so reflection rays hit it.
    emitter = np.zeros((h, w), dtype=bool)
    emitter[24:72, 16:36] = True
    depth[emitter] = 1.65
    normals[emitter, 0] = 0.50
    normals[emitter, 2] = -0.86

    radiance = np.full((h, w, 3), 0.05, dtype=np.float32)
    radiance[emitter] = np.array([1.8, 0.15, 0.05], dtype=np.float32)

    metalness = np.where(mirror, 0.95, 0.0).astype(np.float32)
    roughness = np.where(mirror, 0.08, 0.85).astype(np.float32)
    spec_level = np.full((h, w), 0.04, dtype=np.float32)
    spec_col = np.full((h, w, 3), 0.92, dtype=np.float32)
    env_fallback = np.full((h, w, 3), 0.08, dtype=np.float32)

    sc = SceneBuffers(
        rgb_srgb=np.clip(radiance, 0.0, 1.0),
        depth=depth,
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        normals=normals,
    )
    cam = CameraModel(fx=120.0, fy=120.0, cx=w * 0.5, cy=h * 0.5)
    from relight_engine.geometry import backproject_depth
    pts = backproject_depth(depth, cam)

    ssr = compute_screen_space_reflections(
        sc, cam, pts, normals, radiance, metalness, roughness, spec_level, spec_col,
        env_fallback=env_fallback, max_steps=40, strength=1.0, r_subject=0.75,
    )
    # Mirror strip reflects the red emitter (`R > G` and `R > fallback`).
    assert float(np.mean(ssr[mirror, 0])) > float(np.mean(ssr[mirror, 1])) * 2.0
    assert float(np.mean(ssr[mirror, 0])) > 0.25
    # Non-metallic, matte pixels stay strictly unchanged (`== 0.0`).
    assert float(np.max(np.abs(ssr[~mirror]))) == 0.0


def test_burley_kulla_conty_specular_aa_energy_and_smoothing():
    # 1. Burley diffuse stays 0 at N.L=0 and modulates rough grazing diffuse smoothly.
    nrm = np.array([[[0.0, 0.0, -1.0], [0.85, 0.0, -math_sqrt_pos(1.0 - 0.85 * 0.85)]]], dtype=np.float32)
    view = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), nrm.shape).copy()
    ldir = np.broadcast_to(np.array([0.85, 0.0, -0.526], dtype=np.float32), nrm.shape).copy()
    f_smooth = _burley_diffuse_factor(nrm, view, ldir, np.full((1, 2), 0.1, dtype=np.float32))
    f_rough = _burley_diffuse_factor(nrm, view, ldir, np.full((1, 2), 0.9, dtype=np.float32))
    assert np.all(np.isfinite(f_smooth)) and np.all(np.isfinite(f_rough))
    assert float(f_rough[0, 0]) > float(f_smooth[0, 0])

    # 2. Kulla-Conty multiscatter adds energy for rough white conductor without exceeding energy conservation (< 1.0).
    h, w = 8, 8
    n = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (h, w, 3)).copy()
    v = np.broadcast_to(np.array([0.3, 0.0, -0.9539], dtype=np.float32), (h, w, 3)).copy()
    l = np.broadcast_to(np.array([-0.5, 0.2, -0.8426], dtype=np.float32), (h, w, 3)).copy()
    r_high = np.full((h, w), 0.85, dtype=np.float32)
    m_one = np.ones((h, w), dtype=np.float32)
    s_lvl = np.full((h, w), 0.04, dtype=np.float32)
    s_col = np.ones((h, w, 3), dtype=np.float32)
    spec_single = _ggx_specular(n, v, l, r_high, m_one, s_lvl, s_col, kulla_conty=False)
    spec_kc = _ggx_specular(n, v, l, r_high, m_one, s_lvl, s_col, kulla_conty=True)
    assert float(np.mean(spec_kc)) > float(np.mean(spec_single)) * 1.15
    e_val, _ = _sample_kc_e(np.full((h, w), 0.7, dtype=np.float32), r_high)
    kc_term = _kulla_conty_compensation(np.full((h, w), 0.6, dtype=np.float32), np.full((h, w), 0.7, dtype=np.float32), r_high, np.ones((h, w, 3), dtype=np.float32))
    assert float(np.mean(e_val)) < 0.90 and float(np.mean(kc_term)) > 0.01

    # 3. Specular AA raises roughness on jagged high-variance normals while preserving flat normals.
    n_grid = np.zeros((16, 16, 3), dtype=np.float32)
    n_grid[..., 2] = -1.0
    n_noisy = n_grid.copy()
    n_noisy[:, ::2, 0] = 0.65
    n_noisy[:, 1::2, 0] = -0.65
    n_noisy /= np.linalg.norm(n_noisy, axis=-1, keepdims=True)
    r_base = np.full((16, 16), 0.08, dtype=np.float32)
    assert float(np.max(np.abs(_specular_aa_roughness(r_base, n_grid) - r_base))) < 1e-6
    assert float(np.mean(_specular_aa_roughness(r_base, n_noisy))) > 0.25


def math_sqrt_pos(x: float) -> float:
    return float(np.sqrt(max(x, 0.0)))


def test_textured_conductor_calibration_detects_chrome_star_not_manga():
    # Synthetic sculpted neutral chrome vs flat 2D halftone
    h, w = 80, 80
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - 40.0) ** 2 + (yy - 40.0) ** 2) / (26.0 ** 2)
    sphere = r2 <= 1.0
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    normals[sphere, 0] = (xx[sphere] - 40.0) / 26.0
    normals[sphere, 1] = -(yy[sphere] - 40.0) / 26.0
    normals[sphere, 2] = -np.sqrt(np.maximum(1.0 - normals[sphere, 0] ** 2 - normals[sphere, 1] ** 2, 0.08))
    depth = np.full((h, w), 3.0, dtype=np.float32)
    depth[sphere] = 1.9 - 0.35 * np.cos((xx[sphere] - 40.0) * 0.45)

    # Engraved 3D metallic ridges (medium-scale wave across curvature, not 1px binary stipple)
    ridges = np.where(sphere, 0.35 + 0.55 * np.sin((xx - 40.0) * 0.45 + (yy - 40.0) * 0.25), 0.02)
    rgb_chrome = np.repeat(np.clip(ridges, 0.0, 0.98)[..., None], 3, axis=-1).astype(np.float32)
    sc_chrome = SceneBuffers(
        rgb_srgb=rgb_chrome, depth=depth, depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32), lightable_mask=np.ones((h, w), dtype=np.float32),
        normals=normals, geometry_confidence=np.ones((h, w), dtype=np.float32),
    )
    res_syn = calibrate_conductor_from_appearance(sc_chrome, textured_conductor=True)
    assert res_syn is not None
    assert float(np.mean(res_syn[0][sphere] > 0.2)) > 0.20

    # Real workspace smoke test when artifacts are present
    out_root = Path(__file__).resolve().parents[1] / "outputs"
    star_dir = out_root / "chrome_star_mps"
    manga_dir = out_root / "manga_user_analysis"
    if (star_dir / "scene_manifest.json").is_file() and (manga_dir / "scene_manifest.json").is_file():
        from relight_engine.workflows import load_scene_artifacts
        sc_star = load_scene_artifacts(star_dir)[0]
        y_star = 0.299 * sc_star.rgb_srgb[..., 0] + 0.587 * sc_star.rgb_srgb[..., 1] + 0.114 * sc_star.rgb_srgb[..., 2]
        obj_star = y_star > 0.03
        res_star = calibrate_conductor_from_appearance(sc_star, textured_conductor=True)
        assert res_star is not None
        assert float(np.mean(res_star[0][obj_star] > 0.2)) >= 0.12

        sc_manga = load_scene_artifacts(manga_dir)[0]
        res_manga = calibrate_conductor_from_appearance(sc_manga, textured_conductor=True)
        manga_frac = float(np.mean(res_manga[0] > 0.2)) if res_manga is not None else 0.0
        assert manga_frac < 0.02


def test_phase6_full_pipeline_zero_gate_invariance_and_noop_identity():
    h, w = 64, 64
    depth = np.full((h, w), 2.5, dtype=np.float32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0

    # Left half: neutral matte wall (subsurface=0, metalness=0, roughness=0.80) -> untouched gate
    # Right lower quadrant: skin with subsurface=0.45
    rgb = np.full((h, w, 3), 0.35, dtype=np.float32)
    rgb[:, 36:] = np.array([0.62, 0.44, 0.35], dtype=np.float32)
    subsurface = np.zeros((h, w), dtype=np.float32)
    subsurface[:, 36:] = 0.45
    metalness = np.zeros((h, w), dtype=np.float32)
    roughness = np.full((h, w), 0.80, dtype=np.float32)

    scene = SceneBuffers(
        rgb_srgb=rgb,
        depth=depth,
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        subsurface=subsurface,
        metalness=metalness,
        roughness=roughness,
        albedo=rgb.copy(),
        source_shading=np.full((h, w, 3), 0.65, dtype=np.float32),
    )
    cam = CameraModel(fx=80.0, fy=80.0, cx=32.0, cy=32.0)
    src_rig = LightingRig(
        lights=[Light(name="src", kind="directional", strength=1.2, color=(1.0, 1.0, 1.0), direction=(0.0, 0.2, -1.0))],
        ambient_strength=0.18,
    )
    tgt_rig = LightingRig(
        lights=[Light(name="tgt", kind="directional", strength=1.4, color=(1.0, 0.92, 0.84), direction=(0.5, 0.2, -0.85))],
        ambient_strength=0.14,
    )

    s_off = EngineSettings(
        renderer_mode="ratio",
        detail_preservation_mode="wavelet",
        ssss_enabled=False,
        ssss_transmission=False,
        ssr_enabled=False,
    )
    s_on = EngineSettings(
        renderer_mode="ratio",
        detail_preservation_mode="wavelet",
        ssss_enabled=True,
        ssss_transmission=True,
        ssr_enabled=True,
    )
    res_off = relight(scene, cam, src_rig, tgt_rig, s_off)
    res_on = relight(scene, cam, src_rig, tgt_rig, s_on)

    # Pure matte left edge far from the subsurface boundary has zero difference (< 1e-4).
    assert float(np.max(np.abs(res_on.rgb_srgb[:, :24] - res_off.rgb_srgb[:, :24]))) < 1e-4

    # No-op rig identity holds even when Phase 6 features are enabled.
    res_noop = relight(scene, cam, src_rig, src_rig, s_on)
    assert float(np.mean(np.abs(res_noop.rgb_srgb - scene.rgb_srgb))) < 0.02
