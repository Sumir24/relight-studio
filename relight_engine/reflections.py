"""Screen-space reflections (SSR) traced through a Hi-Z depth pyramid with dome fallback."""
from __future__ import annotations

import numpy as np

from .contracts import CameraModel, SceneBuffers


def _build_hiz_ssr_pyramid(depth: np.ndarray, max_levels: int = 5) -> list[np.ndarray]:
    """Build exact 2x2-block min-depth pyramid for conservative SSR acceleration."""
    cur_min = np.where(depth > 0, depth, np.float32(1e9)).astype(np.float32)
    pyr: list[np.ndarray] = [cur_min]
    for _ in range(max_levels):
        ch, cw = cur_min.shape
        if ch < 2 and cw < 2:
            break
        pad_h = ch & 1
        pad_w = cw & 1
        src = np.pad(cur_min, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=np.float32(1e9))
        sh, sw = src.shape
        blocks = src.reshape(sh // 2, 2, sw // 2, 2)
        next_min = np.minimum(
            np.minimum(blocks[:, 0, :, 0], blocks[:, 0, :, 1]),
            np.minimum(blocks[:, 1, :, 0], blocks[:, 1, :, 1]),
        ).astype(np.float32)
        pyr.append(next_min)
        cur_min = next_min
    return pyr


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _bilinear_sample_rgb(img: np.ndarray, ux: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Bilinearly sample HxWx3 radiance map at floating pixel coordinates (ux, vy)."""
    h, w, _ = img.shape
    x = np.clip(ux, 0.0, float(w - 1))
    y = np.clip(vy, 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0)[..., None].astype(np.float32)
    wy = (y - y0)[..., None].astype(np.float32)
    return (
        (1.0 - wx) * (1.0 - wy) * img[y0, x0]
        + wx * (1.0 - wy) * img[y0, x1]
        + (1.0 - wx) * wy * img[y1, x0]
        + wx * wy * img[y1, x1]
    ).astype(np.float32)


def compute_screen_space_reflections(
    scene: SceneBuffers,
    camera: CameraModel,
    points: np.ndarray,
    normals: np.ndarray,
    radiance: np.ndarray,
    metalness: np.ndarray,
    roughness: np.ndarray,
    specular_level: np.ndarray,
    specular_color: np.ndarray,
    env_fallback: np.ndarray | None = None,
    *,
    max_steps: int = 32,
    strength: float = 0.65,
    r_subject: float | None = None,
    return_delta: bool = False,
) -> np.ndarray:
    """Trace screen-space reflection rays `R = reflect(-V, N)` via Hi-Z depth traversal.

    Operates strictly on shiny/metallic pixels (`metalness > 0.2` or `roughness < 0.35`),
    returning exact zeros elsewhere (`max abs diff == 0.0`), with smooth edge fading and
    studio-dome fallback when rays miss or leave the viewport.

    With return_delta=True, return the signed replacement for an environment
    term already in the lighting buffer: strength * confidence * (hit - env).
    Misses then contribute zero instead of adding the environment a second time.
    """
    depth = np.asarray(scene.depth, dtype=np.float32)
    h, w = depth.shape
    if return_delta and (not np.isfinite(strength) or not 0.0 <= strength <= 1.0):
        raise ValueError("SSR replacement strength must be finite and in [0,1].")
    if float(strength) <= 0.0:
        return np.zeros((h, w, 3), dtype=np.float32)

    m_arr = np.clip(np.asarray(metalness, dtype=np.float32), 0.0, 1.0)
    r_arr = np.clip(np.asarray(roughness, dtype=np.float32), 0.04, 1.0)
    active = (depth > 0) & ((m_arr > 0.20) | (r_arr < 0.35))
    if not np.any(active):
        return np.zeros((h, w, 3), dtype=np.float32)

    if r_subject is None:
        from .geometry import estimate_subject_bounding_sphere
        _, r_subj, _, _ = estimate_subject_bounding_sphere(scene, camera=camera, points=points)
    else:
        r_subj = float(r_subject)
    r_scale = max(float(r_subj), 0.35)

    view = _normalize(-points)
    ndotv = np.clip(np.sum(normals * view, axis=-1), 1e-4, 1.0)
    refl = _normalize(2.0 * ndotv[..., None] * normals - view)

    # Compact active index gather so non-reflective background/skin incurs minimal compute.
    ys, xs = np.where(active)
    pts_a = points[ys, xs]
    ref_a = refl[ys, xs]
    z0_a = depth[ys, xs]

    n_act = len(ys)
    # Rays strongly facing toward camera (z_dir < 0) need forward step bounds within z > 0.05.
    max_dist = 2.0 * r_scale
    step_start = max(0.03 * r_scale, 0.015)
    t_grid = np.linspace(step_start, max_dist, max(int(max_steps), 8), dtype=np.float32)
    ray_thickness = max(0.14 * r_scale, 0.06)

    pyr = _build_hiz_ssr_pyramid(depth)
    coarse_lvl = min(2, len(pyr) - 1)
    coarse_hiz = pyr[coarse_lvl]
    coarse_div = 1 << coarse_lvl
    ch, cw = coarse_hiz.shape

    hit_mask = np.zeros(n_act, dtype=bool)
    hit_u = np.zeros(n_act, dtype=np.float32)
    hit_v = np.zeros(n_act, dtype=np.float32)
    t_prev = np.full(n_act, step_start, dtype=np.float32)

    fx = float(camera.fx)
    fy = float(camera.fy)
    cx = float(camera.cx)
    cy = float(camera.cy)

    # Only trace rays pointing away from grazing self-intersection.
    alive = (np.sum(normals[ys, xs] * ref_a, axis=-1) > -0.15)

    for step_idx, t_cur in enumerate(t_grid):
        rem = alive & (~hit_mask)
        if not np.any(rem):
            break
        p_cur = pts_a[rem] + ref_a[rem] * t_cur
        z_ray = p_cur[:, 2]
        # Camera behind clipping
        in_z = z_ray > 0.05
        u_cur = cx + fx * p_cur[:, 0] / np.maximum(z_ray, 0.05)
        v_cur = cy - fy * p_cur[:, 1] / np.maximum(z_ray, 0.05)
        in_xy = (u_cur >= 0.0) & (u_cur <= float(w - 1)) & (v_cur >= 0.0) & (v_cur <= float(h - 1))
        valid_ray = in_z & in_xy

        # Terminate rays that exited screen early
        rem_idx = np.flatnonzero(rem)
        alive[rem_idx[~in_z | (~in_xy)]] = False
        if not np.any(valid_ray):
            continue

        vr_idx = rem_idx[valid_ray]
        uc = u_cur[valid_ray]
        vc = v_cur[valid_ray]
        zr = z_ray[valid_ray]

        # Hi-Z conservative coarse reject: if ray sits closer than min-Z in tile, it cannot hit yet.
        cu = np.clip((uc / coarse_div).astype(np.int32), 0, cw - 1)
        cv_i = np.clip((vc / coarse_div).astype(np.int32), 0, ch - 1)
        z_coarse = coarse_hiz[cv_i, cu]
        need_fine = zr >= (z_coarse - 1e-3)
        if not np.any(need_fine):
            t_prev[vr_idx] = t_cur
            continue

        f_idx = vr_idx[need_fine]
        uf = np.clip(np.rint(uc[need_fine]).astype(np.int32), 0, w - 1)
        vf = np.clip(np.rint(vc[need_fine]).astype(np.int32), 0, h - 1)
        z_scene = depth[vf, uf]
        zf = zr[need_fine]

        dz = zf - z_scene
        # True intersection: ray stepped behind valid surface within bounded thickness, avoiding self-hit.
        is_hit = (z_scene > 0.0) & (dz > 1e-3) & (dz < ray_thickness) & (step_idx > 0 or t_cur > 0.04 * r_scale)
        if np.any(is_hit):
            h_idx = f_idx[is_hit]
            # 3-step binary refinement between t_prev and t_cur for crisp reflection edges.
            t_lo = t_prev[h_idx].copy()
            t_hi = np.full(len(h_idx), t_cur, dtype=np.float32)
            for _ in range(3):
                t_mid = 0.5 * (t_lo + t_hi)
                pm = pts_a[h_idx] + ref_a[h_idx] * t_mid[:, None]
                zm = np.maximum(pm[:, 2], 0.05)
                um = np.clip(np.rint(cx + fx * pm[:, 0] / zm).astype(np.int32), 0, w - 1)
                vm = np.clip(np.rint(cy - fy * pm[:, 1] / zm).astype(np.int32), 0, h - 1)
                zs = depth[vm, um]
                behind = (zs > 0.0) & (pm[:, 2] > zs)
                t_hi = np.where(behind, t_mid, t_hi)
                t_lo = np.where(behind, t_lo, t_mid)
            p_hit = pts_a[h_idx] + ref_a[h_idx] * (0.5 * (t_lo + t_hi))[:, None]
            zh = np.maximum(p_hit[:, 2], 0.05)
            hit_u[h_idx] = cx + fx * p_hit[:, 0] / zh
            hit_v[h_idx] = cy - fy * p_hit[:, 1] / zh
            hit_mask[h_idx] = True

        t_prev[vr_idx] = t_cur

    out_ssr = np.zeros((h, w, 3), dtype=np.float32)
    if np.any(hit_mask):
        hy = ys[hit_mask]
        hx = xs[hit_mask]
        sampled = _bilinear_sample_rgb(radiance, hit_u[hit_mask], hit_v[hit_mask])
        # Suppress hot self-feedback spikes while retaining sharp crisp reflections.
        sampled = np.clip(sampled, 0.0, 4.0)

        edge_margin = max(0.06 * float(min(h, w)), 2.0)
        eu = np.minimum(hit_u[hit_mask], float(w - 1) - hit_u[hit_mask]) / edge_margin
        ev = np.minimum(hit_v[hit_mask], float(h - 1) - hit_v[hit_mask]) / edge_margin
        edge_fade = np.clip(np.minimum(eu, ev), 0.0, 1.0)
        rough_fade = np.clip((0.55 - r_arr[hy, hx]) / 0.35, 0.08, 1.0)
        hit_conf = (edge_fade * rough_fade).astype(np.float32)

        f0_d = (0.04 + 0.12 * np.clip(specular_level[hy, hx], 0.0, 1.0))[..., None]
        f0_c = np.clip(specular_color[hy, hx], 0.0, 1.0)
        m_h = m_arr[hy, hx][..., None]
        f0 = f0_d * (1.0 - m_h) + f0_c * m_h
        ndv_h = ndotv[hy, hx][..., None]
        fresnel = f0 + (np.maximum(1.0 - r_arr[hy, hx][..., None], f0) - f0) * np.power(1.0 - ndv_h, 5.0)

        # Blend hit radiance with studio dome fallback where hit confidence drops.
        if return_delta:
            fallback = env_fallback[hy, hx] if env_fallback is not None else 0.0
            ssr_val = hit_conf[..., None] * (sampled * fresnel - fallback)
        elif env_fallback is not None:
            fb_h = env_fallback[hy, hx]
            ssr_val = sampled * hit_conf[..., None] * fresnel + fb_h * (1.0 - hit_conf[..., None])
        else:
            ssr_val = sampled * hit_conf[..., None] * fresnel
        out_ssr[hy, hx] = (ssr_val * float(strength)).astype(np.float32)

    # Also keep optional studio fallback softly blended on active miss pixels when supplied.
    if env_fallback is not None and not return_delta:
        miss_mask = active.copy()
        if np.any(hit_mask):
            miss_mask[ys[hit_mask], xs[hit_mask]] = False
        if np.any(miss_mask):
            rough_w = np.clip((0.55 - r_arr[miss_mask]) / 0.35, 0.08, 1.0)[..., None]
            out_ssr[miss_mask] = (env_fallback[miss_mask] * rough_w * float(strength) * 0.35).astype(np.float32)

    out_ssr[~active] = 0.0
    return out_ssr if return_delta else np.maximum(out_ssr, 0.0).astype(np.float32)
