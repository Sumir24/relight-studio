"""Phase 4 Skin Fidelity tests: mask false-positives, token boundaries, material fills, and ratio-mode gating."""
from __future__ import annotations

import numpy as np

from relight_engine.calibration import (
    apply_skin_material_priors,
    compute_skin_likelihood_map,
)
from relight_engine.contracts import (
    CameraModel,
    EngineSettings,
    Light,
    LightingRig,
    SceneBuffers,
    SkinFidelityParams,
)
from relight_engine.engine import relight, prepare_relight_session


def _lap_rms(img: np.ndarray, roi: np.ndarray) -> float:
    g = img.mean(axis=-1)
    lap = g[1:-1, 1:-1] * 4.0 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    m = roi[1:-1, 1:-1]
    return float(np.sqrt(np.mean(lap[m] ** 2)))


def test_skin_mask_no_false_positives_under_colored_light_and_non_skin_surfaces():
    """Wood, sand, cardboard, leather, copper, and warm-light-tinted neutral walls stay zero."""
    h, w = 96, 96
    rng = np.random.default_rng(7)
    rgb = np.full((h, w, 3), 0.12, dtype=np.float32)
    depth = np.full((h, w), 3.0, dtype=np.float32)
    metalness = np.zeros((h, w), dtype=np.float32)

    # Neutral wall/plaster heavily tinted by warm peach/orange colored light (mimics R>G>B skin chromaticity)
    rgb[8:30, 8:30] = np.array([0.74, 0.56, 0.42], dtype=np.float32)
    # Wood with grain outside person masks
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wood_tex = 0.08 * np.sin(xx[8:30, 38:62] * 1.4) + 0.03 * rng.standard_normal((22, 24))
    rgb[8:30, 38:62] = np.clip(np.array([0.55, 0.36, 0.22])[None, None, :] + wood_tex[..., None], 0.0, 1.0)
    # Sand
    rgb[8:30, 68:90] = np.clip(np.array([0.76, 0.66, 0.46]) + 0.05 * rng.standard_normal((22, 22, 1)), 0.0, 1.0)
    # Cardboard
    rgb[40:64, 8:32] = np.array([0.62, 0.48, 0.34], dtype=np.float32)
    # Leather
    rgb[40:64, 38:62] = np.clip(np.array([0.46, 0.28, 0.20]) + 0.09 * rng.standard_normal((24, 24, 1)), 0.0, 1.0)
    # Copper conductor
    rgb[40:64, 68:90] = np.array([0.80, 0.48, 0.33], dtype=np.float32)
    metalness[40:64, 68:90] = 0.85

    # Even if architectural or cardboard semantic masks are present, false positives stay < 0.05
    masks = {
        "wall": np.pad(np.ones((22, 22), dtype=np.float32), ((8, 66), (8, 66))),
        "cardboard": np.pad(np.ones((24, 24), dtype=np.float32), ((40, 32), (8, 64))),
        "house": np.zeros((h, w), dtype=np.float32),
    }
    sw = compute_skin_likelihood_map(
        rgb,
        semantic_masks=masks,
        depth=depth,
        material_maps={"metalness": metalness},
        min_skin_confidence=0.35,
    )
    assert float(np.max(sw)) < 0.05


def test_skin_mask_handles_shirtless_token_and_overlapping_hair_over_face():
    """Word-boundary matching avoids excluding `shirtless_young_man`, and `human_face` survives coarse `hair` overlap."""
    h, w = 80, 80
    rgb = np.full((h, w, 3), 0.18, dtype=np.float32)
    # Warm lit human face region
    rgb[20:56, 22:58] = np.array([0.65, 0.44, 0.35], dtype=np.float32)
    # Dark bangs on upper forehead inside coarse hair + face overlap
    rgb[20:27, 22:58] = np.array([0.07, 0.06, 0.06], dtype=np.float32)

    face = np.zeros((h, w), dtype=np.float32)
    face[20:56, 22:58] = 1.0
    hair = np.zeros((h, w), dtype=np.float32)
    hair[12:56, 18:62] = 1.0  # Coarse Grounded-SAM2 hair blob overlapping face
    shirtless_man = np.zeros((h, w), dtype=np.float32)
    shirtless_man[10:78, 10:70] = 1.0

    sw = compute_skin_likelihood_map(
        rgb,
        semantic_masks={
            "human_face": face,
            "long_black_hair": hair,
            "shirtless_young_man": shirtless_man,
        },
        min_skin_confidence=0.35,
    )
    # Lit warm cheeks inside human_face are recovered despite overlapping coarse hair and `shirtless_` token
    assert float(np.mean(sw[32:52, 26:54])) > 0.70
    # Dark hair bangs remain excluded
    assert float(np.mean(sw[20:24, 26:54])) < 0.15


def test_skin_material_fill_only_populates_missing_channels():
    """Phase 4 fills subsurface=0.30, roughness=0.54, metalness=0.0, specular_level=0.035 only where None."""
    h, w = 24, 24
    rgb = np.full((h, w, 3), 0.25, dtype=np.float32)
    skin_w = np.zeros((h, w), dtype=np.float32)
    skin_w[4:16, 4:16] = 1.0

    # Case 1: all missing -> all 4 channels populated with exact Phase 4 values on skin_w==1 and default fallback on skin_w==0
    sc_none = SceneBuffers(
        rgb_srgb=rgb,
        depth=np.full((h, w), 2.0, dtype=np.float32),
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
    )
    filled = apply_skin_material_priors(sc_none, skin_w, SkinFidelityParams(enabled=True))
    assert filled.subsurface is not None and abs(float(filled.subsurface[10, 10]) - 0.30) < 1e-5
    assert float(filled.subsurface[0, 0]) == 0.0
    assert filled.roughness is not None and abs(float(filled.roughness[10, 10]) - 0.54) < 1e-5
    assert abs(float(filled.roughness[0, 0]) - 0.75) < 1e-5
    assert filled.metalness is not None and float(filled.metalness[10, 10]) == 0.0
    assert filled.specular_level is not None and abs(float(filled.specular_level[10, 10]) - 0.035) < 1e-5
    assert abs(float(filled.specular_level[0, 0]) - 0.04) < 1e-5

    # Case 2: user/model already supplied roughness and metalness -> preserved verbatim, only missing sss/spec_level filled
    user_r = np.full((h, w), 0.33, dtype=np.float32)
    user_m = np.full((h, w), 0.12, dtype=np.float32)
    sc_partial = SceneBuffers(
        rgb_srgb=rgb,
        depth=np.full((h, w), 2.0, dtype=np.float32),
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        roughness=user_r,
        metalness=user_m,
    )
    filled_p = apply_skin_material_priors(sc_partial, skin_w, SkinFidelityParams(enabled=True))
    assert np.allclose(filled_p.roughness, user_r)
    assert np.allclose(filled_p.metalness, user_m)
    assert filled_p.subsurface is not None and abs(float(filled_p.subsurface[10, 10]) - 0.30) < 1e-5


def test_ratio_mode_skin_fidelity_and_non_skin_invariance():
    """Phase 4 skin fidelity reduces skin over-brightening & lap_rms inflation in ratio mode while keeping non-skin exact."""
    h, w = 64, 96
    cam = CameraModel(90.0, 90.0, w / 2.0, h / 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = 0.025 * np.sin(xx * 1.4) * np.cos(yy * 1.4)

    rgb = np.full((h, w, 3), 0.25, dtype=np.float32)
    r2_s = ((xx - 28.0) ** 2 + (yy - 32.0) ** 2) / (16.0 ** 2)
    skin_reg = r2_s <= 1.0
    rgb[skin_reg] = np.clip(
        np.array([0.56, 0.40, 0.33], dtype=np.float32)[None, :] + tex[skin_reg, None], 0.05, 0.95
    )
    metal_reg = (xx >= 58) & (xx <= 82) & (yy >= 14) & (yy <= 50)
    rgb[metal_reg] = np.array([0.45, 0.46, 0.48], dtype=np.float32)

    depth = np.full((h, w), 3.0, dtype=np.float32)
    depth[skin_reg] = 2.0 - 0.35 * (1.0 - r2_s[skin_reg])
    depth[metal_reg] = 1.9 - 0.25 * (1.0 - ((xx[metal_reg] - 70.0) / 12.0) ** 2)
    # Deliberate foreground skirt edge pixel to verify clean_depth_skirt doesn't leak skin_w across 0-gate
    depth[10:12, 50:56] = 2.15

    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    normals[skin_reg, 0] = (xx[skin_reg] - 28.0) / 18.0
    normals[skin_reg, 1] = -(yy[skin_reg] - 32.0) / 18.0
    normals[skin_reg, 2] = -np.sqrt(np.maximum(1.0 - normals[skin_reg, 0] ** 2 - normals[skin_reg, 1] ** 2, 0.08))

    face_mask = np.zeros((h, w), dtype=np.float32)
    face_mask[14:50, 10:46] = 1.0
    metalness = np.zeros((h, w), dtype=np.float32)
    metalness[metal_reg] = 0.90

    scene = SceneBuffers(
        rgb_srgb=rgb,
        depth=depth,
        depth_kind="relative",
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        metalness=metalness,
        semantic_masks={"face": face_mask},
    )
    src_rig = LightingRig(ambient_strength=0.45, lights=(Light("s", "directional", direction=(0, 0, -1), strength=0.45, casts_shadows=False),))
    tgt_rig = LightingRig(
        ambient_strength=0.18,
        lights=(
            Light("k1", "point", position=(-1.2, 0.2, 0.8), color=(1.0, 0.82, 0.65), strength=3.2, radius=0.25),
            Light("k2", "point", position=(1.1, 0.1, 0.9), color=(0.55, 0.72, 1.0), strength=2.4, radius=0.25),
        ),
    )

    s_off = EngineSettings.studio_3d(renderer_mode="ratio", skin_fidelity=SkinFidelityParams(enabled=False))
    s_on = EngineSettings.studio_3d(renderer_mode="ratio", skin_fidelity=SkinFidelityParams(enabled=True))
    res_off = relight(scene, cam, src_rig, tgt_rig, s_off)
    res_on = relight(scene, cam, src_rig, tgt_rig, s_on)

    assert float(np.mean(res_on.rgb_srgb[skin_reg])) <= float(np.mean(res_off.rgb_srgb[skin_reg]))
    skin_interior = r2_s <= 0.72
    lap_off = _lap_rms(res_off.rgb_srgb, skin_interior) / max(_lap_rms(scene.rgb_srgb, skin_interior), 1e-6)
    lap = _lap_rms(res_on.rgb_srgb, skin_interior) / max(_lap_rms(scene.rgb_srgb, skin_interior), 1e-6)
    assert lap <= lap_off
    assert 0.85 <= lap <= 1.15

    sw = compute_skin_likelihood_map(scene.rgb_srgb, scene.semantic_masks, scene.depth, {"metalness": metalness})
    non_skin = sw == 0.0
    assert float(np.max(np.abs(res_on.rgb_srgb[non_skin] - res_off.rgb_srgb[non_skin]))) < 1e-4

    # Session parity check in ratio mode
    sess = prepare_relight_session(scene, cam, src_rig, s_on)
    res_sess = sess.render(tgt_rig, s_on)
    assert res_sess.metrics["renderer_mode"] == "ratio"
    assert float(np.mean(res_sess.rgb_srgb[skin_reg])) <= float(np.mean(res_off.rgb_srgb[skin_reg]))
