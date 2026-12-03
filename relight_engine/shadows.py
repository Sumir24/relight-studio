from __future__ import annotations
import os
import numpy as np
import cv2
from .contracts import CameraModel, SceneBuffers, EngineSettings


def _foreground_silhouette_rim(depth: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Detect curved foreground silhouette edges overlooking deeper background so limbs do not self-outline."""
    valid = depth > 0
    max_bg = np.zeros_like(depth, dtype=np.float32)
    for dy, dx in (
        (-2, 0), (2, 0), (0, -2), (0, 2),
        (-5, 0), (5, 0), (0, -5), (0, 5),
        (-9, 0), (9, 0), (0, -9), (0, 9),
        (-13, 0), (13, 0), (0, -13), (0, 13),
    ):
        dn = np.roll(np.roll(depth, dy, axis=0), dx, axis=1)
        vn = np.roll(np.roll(valid, dy, axis=0), dx, axis=1).copy()
        if dy > 0:
            vn[:dy, :] = False
        elif dy < 0:
            vn[dy:, :] = False
        if dx > 0:
            vn[:, :dx] = False
        elif dx < 0:
            vn[:, dx:] = False
        cand = np.where(valid & vn, dn, 0.0)
        max_bg = np.maximum(max_bg, cand)
    fg_drop_rel = np.where(valid, np.maximum(max_bg - depth, 0.0) / np.maximum(depth, 1e-3), 0.0)
    # Curved/grazing limbs overlooking a deeper jump qualify; flat background walls/floors stay at 0.
    rim_jump = np.clip((fg_drop_rel - 0.03) / 0.11, 0.0, 1.0)
    curved = np.clip((0.975 - np.abs(normals[..., 2])) / 0.35, 0.0, 1.0)
    return (rim_jump * (0.40 + 0.60 * curved)).astype(np.float32)


def _continuous_surface_slope(depth: np.ndarray) -> np.ndarray:
    """Estimate per-pixel continuous surface depth slope without bleeding across silhouette jumps.

    Uses the minimum magnitude of one-sided finite differences along each axis so flat
    receivers immediately adjacent to an occluder keep zero slope inflation (preserving
    tight contact shadows) while curved/foreshortened surfaces scale smoothly.
    """
    valid = depth > 0
    grad_sq = np.zeros_like(depth, dtype=np.float32)
    for axis in (0, 1):
        d_m = np.roll(depth, 1, axis=axis)
        d_p = np.roll(depth, -1, axis=axis)
        v_m = np.roll(valid, 1, axis=axis).copy()
        v_p = np.roll(valid, -1, axis=axis).copy()
        if axis == 0:
            v_m[0, :] = False
            v_p[-1, :] = False
        else:
            v_m[:, 0] = False
            v_p[:, -1] = False
        g_m = np.where(valid & v_m, np.abs(depth - d_m), np.inf)
        g_p = np.where(valid & v_p, np.abs(d_p - depth), np.inf)
        g_min = np.minimum(g_m, g_p)
        g_min = np.where(np.isfinite(g_min), g_min, 0.0)
        g_min = np.minimum(g_min, 0.04 * np.maximum(depth, 1e-3))
        grad_sq += g_min * g_min
    return np.sqrt(grad_sq).astype(np.float32)


def _smooth_visibility_edge_aware(visibility: np.ndarray, depth: np.ndarray,
                                 edge_threshold: float = 0.08, *, stride: int = 1) -> np.ndarray:
    """Smooth step-dithered visibility across continuous surfaces without bleeding across depth steps."""
    valid = depth > 0
    log_d = np.log(np.maximum(depth, 1e-6))
    acc = visibility.astype(np.float32).copy()
    wsum = np.ones_like(acc)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        dy, dx = dy * stride, dx * stride
        vis_n = np.roll(np.roll(visibility, dy, axis=0), dx, axis=1)
        log_n = np.roll(np.roll(log_d, dy, axis=0), dx, axis=1)
        val_n = np.roll(np.roll(valid, dy, axis=0), dx, axis=1).copy()
        if dy > 0:
            val_n[:dy, :] = False
        elif dy < 0:
            val_n[dy:, :] = False
        if dx > 0:
            val_n[:, :dx] = False
        elif dx < 0:
            val_n[:, dx:] = False
        spatial_w = 1.0 if (dy == 0 or dx == 0) else 0.7071
        same_surface = valid & val_n & (np.abs(log_d - log_n) <= edge_threshold)
        w = np.where(same_surface, spatial_w, 0.0).astype(np.float32)
        acc += w * vis_n
        wsum += w
    return np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 1.0).astype(np.float32)


def _pcss_penumbra_smooth(visibility: np.ndarray, depth: np.ndarray,
                          penumbra_px: np.ndarray) -> np.ndarray:
    """Blend depth-aware multi-scale visibility for PCSS-style contact-sharp to far-soft shadows."""
    # Convex weights with explicit depth support keep a valid receiver from
    # borrowing visibility from a separate depth layer or a missing pixel.
    v_med = _smooth_visibility_edge_aware(visibility, depth, stride=2)
    v_wide = _smooth_visibility_edge_aware(v_med, depth, stride=4)
    v_wide = _smooth_visibility_edge_aware(v_wide, depth, stride=4)
    t1 = np.clip(penumbra_px / 2.5, 0.0, 1.0)
    t2 = np.clip((penumbra_px - 2.5) / 4.5, 0.0, 1.0)
    blended = visibility * (1.0 - t1) + v_med * t1
    return np.clip(blended * (1.0 - t2) + v_wide * t2, 0.0, 1.0).astype(np.float32)


def _shadow_depth_sampler(depth: np.ndarray, confidence: np.ndarray | None):
    """Interpolate only continuous depth footprints and retain blocker confidence."""
    stencil = np.ones((3, 3), np.uint8)
    near = cv2.erode(depth, stencil)
    far = cv2.dilate(depth, stencil)
    mixed = (near <= 0.0) | (far > near * np.exp(0.08))
    # Match the weak-depth band already used by the receiver-side shadow guard.
    support = np.ones_like(depth) if confidence is None else np.clip(confidence / 0.25, 0.0, 1.0)
    samples = np.stack((depth, support, mixed), axis=-1).astype(np.float32)

    def sample(x, y):
        nearest = cv2.remap(samples, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        linear = cv2.remap(samples, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        safe = np.where((nearest[..., 2] > 0)[..., None], nearest[..., :2], linear[..., :2])
        return safe[..., 0], safe[..., 1]

    return sample


def _build_hiz_minmax_pyramid(depth_f32: np.ndarray, max_levels: int = 5) -> list[np.ndarray]:
    """Build conservative 3x3-eroded min-depth pyramid levels for Hi-Z shadow ray skipping.

    `pyr[lvl]` at level `k >= 1` has resolution `(ceil(H / 2^k), ceil(W / 2^k))` where each
    cell stores the minimum valid surface depth in its 3x3 neighborhood of 2^k x 2^k tiles.
    """
    valid = depth_f32 > 0
    cur_min = np.where(valid, depth_f32, np.float32(1e9)).astype(np.float32)
    pyr: list[np.ndarray] = [cur_min]
    kernel3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(max_levels):
        ch, cw = cur_min.shape
        if ch < 2 and cw < 2:
            break
        pad_h = ch & 1
        pad_w = cw & 1
        src = np.pad(cur_min, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=np.float32(1e9))
        sh, sw = src.shape
        blocks = src.reshape(sh // 2, 2, sw // 2, 2)
        next_min = np.minimum(np.minimum(blocks[:, 0, :, 0], blocks[:, 0, :, 1]), np.minimum(blocks[:, 1, :, 0], blocks[:, 1, :, 1]))
        # Dilate min across immediate 3x3 neighbor tiles so midpoint queries cover boundary crossings.
        pyr.append(cv2.erode(next_min, kernel3, borderType=cv2.BORDER_REPLICATE).astype(np.float32))
        cur_min = next_min
    return pyr


def _estimate_blocker_world_width(depth: np.ndarray, camera: CameraModel) -> np.ndarray:
    """Estimate local foreground silhouette thickness in world depth units around depth jumps."""
    h, w = depth.shape
    k = max(11, (min(h, w) // 12) | 1)
    k = min(k, 45)
    local_bg = cv2.dilate(depth, np.ones((k, k), dtype=np.uint8))
    fg_step = (depth > 0) & ((local_bg - depth) > (0.22 * np.maximum(depth, 1e-3)))
    if not np.any(fg_step):
        return np.full((h, w), max(float(np.median(depth[depth > 0])) if np.any(depth > 0) else 1.0, 0.5), dtype=np.float32)
    dist_px = cv2.distanceTransform(fg_step.astype(np.uint8), cv2.DIST_L2, 3)
    # Dilate slightly so silhouette rim pixels inherit interior thickness cleanly
    rim_px = cv2.dilate(dist_px, np.ones((5, 5), dtype=np.uint8))
    world_w = ((2.0 * rim_px + 2.0) * depth / max(float(camera.fx), 1.0)).astype(np.float32)
    return np.where(fg_step, np.maximum(world_w, 0.04), np.maximum(depth * 0.5, 0.5)).astype(np.float32)


def ray_visibility(points: np.ndarray, normals: np.ndarray, depth: np.ndarray,
                   camera: CameraModel, to_light: np.ndarray,
                   max_distance: np.ndarray, depth_kind: str,
                   settings: EngineSettings,
                   light_radius: float = 0.0,
                   depth_confidence: np.ndarray | None = None,
                   organic_receiver_mask: np.ndarray | None = None,
                   r_subject: float | None = None,
                   bound_unseen_depth: bool = False) -> np.ndarray:
    """Approximate 2.5D visibility by marching camera-projected rays through the depth map.

    Features grazing- and slope-adaptive self-shadow bias, confidence-aware tolerances,
    vectorized 2D ray stepping, optional coarse-to-fine adaptive step allocation,
    multi-pass edge-aware Bayer smoothing, and PCSS-style penumbra softening.
    """
    h, w = depth.shape
    norm_len = np.sqrt(np.sum(to_light * to_light, axis=-1, keepdims=True))
    direction = to_light / np.maximum(norm_len, 1e-8)
    base_bias = settings.shadow_bias_metric if depth_kind == 'metric' else settings.shadow_bias_relative
    depth_f32 = depth.astype(np.float32, copy=False)
    sample_depth = _shadow_depth_sampler(depth_f32, depth_confidence)
    if depth_kind == 'relative':
        valid_d = depth_f32 > 0
        if np.any(valid_d):
            med_d = float(np.median(depth_f32[valid_d]))
            if med_d < 1.0:
                z_scale = float(np.clip(med_d, 0.4, 1.0))
            elif med_d > 5.0:
                z_scale = float(np.clip(med_d / 5.0, 1.0, 3.0))
            else:
                z_scale = 1.0
            base_bias = base_bias * z_scale

    ndotl = np.clip(np.sum(normals * direction, axis=-1), 0.0, 1.0)
    grazing = 1.0 - ndotl
    cont_dz = _continuous_surface_slope(depth_f32)
    fg_rim_w = _foreground_silhouette_rim(depth_f32, normals)
    if depth_confidence is not None:
        conf_factor = 1.0 + 0.35 * (1.0 - np.clip(depth_confidence.astype(np.float32, copy=False), 0.0, 1.0))
    else:
        conf_factor = np.float32(1.0)

    conf_gated_floors = bool(getattr(settings, "confidence_gated_shadow_floors", False))
    slope_bias_extra = (0.65 * cont_dz * (0.4 + 0.6 * grazing)) if conf_gated_floors else 0.0
    bias_map = (
        base_bias * (1.0 + 3.0 * (grazing * grazing) + 2.5 * fg_rim_w) * conf_factor
        + 1.35 * cont_dz * (0.4 + 0.6 * grazing)
        + slope_bias_extra
    ).astype(np.float32)
    normal_offset = (
        base_bias * (2.0 + 1.5 * (grazing * grazing) + 2.5 * fg_rim_w)
        + (0.35 * cont_dz if conf_gated_floors else 0.0)
    ).astype(np.float32)

    ox = (points[..., 0] + normals[..., 0] * normal_offset).astype(np.float32)
    oy = (points[..., 1] + normals[..., 1] * normal_offset).astype(np.float32)
    oz = (points[..., 2] + normals[..., 2] * normal_offset).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    bayer = (((yy & 1) * 2 + (xx & 1)) * 0.25).astype(np.float32)

    k_area = max(1, int(getattr(settings, "area_shadow_samples", 1)))
    use_area_samples = k_area > 1 and float(light_radius) > 0.04
    n_steps = max(2, settings.shadow_steps)
    if use_area_samples and k_area >= 4:
        n_steps = max(16, int(round(n_steps * 0.85)))
    # Near-field start at 0.025 (with u^1.8 march below) captures tight contact shadows cleanly across blockers.
    step_base = np.linspace(0.025, 0.96, n_steps, dtype=np.float32)
    delta_u = (0.96 - 0.025) / max(n_steps - 1, 1)
    jitter = ((bayer - 0.375) * (delta_u * 0.85)).astype(np.float32)
    inv_soft_width = (1.0 / np.maximum(bias_map * 3.0, 1e-4)).astype(np.float32)

    fx = np.float32(camera.fx)
    fy = np.float32(camera.fy)
    cx = np.float32(camera.cx)
    cy = np.float32(camera.cy)
    if settings.shadow_max_thickness is not None:
        max_t = float(settings.shadow_max_thickness)
    elif conf_gated_floors:
        valid_t = depth_f32 > 0
        med_t = float(np.median(depth_f32[valid_t])) if np.any(valid_t) else 2.0
        max_t = max(0.75 * med_t, 0.65)
    else:
        max_t = None
    inv_fade_w = np.float32(1.0 / max(max_t * 0.35, 1e-4)) if max_t is not None else None
    blocker_w_map = (
        _estimate_blocker_world_width(depth_f32, camera)
        if (max_t is not None and getattr(settings, "shadow_width_aware", False))
        else None
    )

    use_hiz = getattr(settings, "shadow_marcher", "legacy") == "hiz"
    hiz_pyr = _build_hiz_minmax_pyramid(depth_f32) if use_hiz else None
    n_hiz_steps = int(np.clip(int(getattr(settings, "shadow_hiz_steps", 96)), 32, 256))

    def surface_support(penetration, sampled):
        # A single camera depth observes the front of a surface. Directional
        # rays passing far behind it have no evidence of a solid intersection.
        # Use a scale-relative uncertainty band with a continuous far edge.
        thickness = np.maximum(0.10 * sampled, 4.0 * base_bias)
        return np.clip((thickness - penetration) / (0.4 * thickness), 0.0, 1.0)

    def _evaluate_masked_step(
        mx: np.ndarray,
        my: np.ndarray,
        qz: np.ndarray,
        step: np.ndarray,
        sampled: np.ndarray,
        blocker_conf: np.ndarray,
        bias_m: np.ndarray,
        inv_sw_m: np.ndarray,
        vis_m: np.ndarray,
        blk_m: np.ndarray,
        pen_m: np.ndarray,
        bd_m: np.ndarray,
        *,
        apply_thickness_guard: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        inside = (
            (mx >= 1.0) & (mx < (w - 1))
            & (my >= 1.0) & (my < (h - 1))
            & (qz > 0.0) & (sampled > 0.0)
        )
        pen = (qz - bias_m) - sampled
        vh = inside & (pen > 0.0) & (blocker_conf > 0.0)
        if not np.any(vh):
            return vis_m, blk_m, pen_m, bd_m
        rh = np.where(vh, np.minimum(pen * inv_sw_m, 1.0) * blocker_conf, 0.0)
        if apply_thickness_guard and max_t is not None and inv_fade_w is not None:
            fade_m = np.clip((max_t - pen) * inv_fade_w, 0.0, 1.0)
            cand_m = vh & (pen < max_t)
            if np.any(cand_m):
                sy_m = np.clip(np.rint(my[cand_m]).astype(np.intp), 0, h - 1)
                sx_m = np.clip(np.rint(mx[cand_m]).astype(np.intp), 0, w - 1)
                near_dm = depth_f32[sy_m, sx_m]
                near_pm = (qz[cand_m] - bias_m[cand_m]) - near_dm
                cliff_dm = np.abs(sampled[cand_m] - near_dm)
                phantom_m = (
                    ((cliff_dm > np.maximum(0.06 * near_dm, 0.05)) & (near_pm <= 0.0))
                    | ((cliff_dm > max_t * 0.5) & (near_pm >= max_t))
                    | ((step[cand_m] < 0.015) & (cliff_dm > np.maximum(0.04 * near_dm, 0.03)))
                )
                f_cm = fade_m[cand_m]
                if blocker_w_map is not None:
                    local_tm = np.minimum(max_t, 1.15 * blocker_w_map[sy_m, sx_m] + 0.04 * near_dm)
                    f_wm = np.clip((local_tm - pen[cand_m]) / np.maximum(local_tm * 0.35, 1e-4), 0.0, 1.0)
                    f_cm = np.minimum(f_cm, f_wm)
                if np.any(phantom_m):
                    f_cm[phantom_m] = 0.0
                fade_m[cand_m] = f_cm
            rh *= fade_m
        if bound_unseen_depth:
            rh *= surface_support(pen, sampled)
        hm = rh > 0.15
        blk_m = np.where(hm, np.minimum(blk_m, step), blk_m)
        pen_m = np.where(hm, np.maximum(pen_m, pen), pen_m)
        bd_m = np.where(hm, np.minimum(bd_m, sampled), bd_m)
        vis_m = np.minimum(vis_m, 1.0 - rh)
        return vis_m, blk_m, pen_m, bd_m

    def _march_single_direction(ray_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dx = (ray_dir[..., 0] * max_distance).astype(np.float32)
        dy = (ray_dir[..., 1] * max_distance).astype(np.float32)
        dz = (ray_dir[..., 2] * max_distance).astype(np.float32)
        vis_acc = np.ones((h, w), np.float32)
        blk_acc = np.full((h, w), 1.0, np.float32)
        pen_acc = np.zeros((h, w), np.float32)
        bd_acc = np.full((h, w), np.inf, np.float32)

        def _march_steps(base_u_list: np.ndarray, mask: np.ndarray | None = None) -> None:
            nonlocal vis_acc, blk_acc, pen_acc, bd_acc
            if mask is None:
                for base_u in base_u_list:
                    u_step = np.clip(np.float32(base_u) + jitter, 0.02, 0.98)
                    step = u_step * np.power(u_step, 0.8, dtype=np.float32)
                    qz = oz + dz * step
                    safe_z = np.maximum(qz, 1e-5)
                    inv_z = np.float32(1.0) / safe_z
                    map_x = fx * (ox + dx * step) * inv_z + cx
                    map_y = cy - fy * (oy + dy * step) * inv_z
                    sampled, blocker_conf = sample_depth(map_x, map_y)
                    inside = (
                        (map_x >= 1.0) & (map_x < (w - 1))
                        & (map_y >= 1.0) & (map_y < (h - 1))
                        & (qz > 0.0) & (sampled > 0.0)
                    )
                    penetration = (qz - bias_map) - sampled
                    valid_hit = inside & (penetration > 0.0) & (blocker_conf > 0.0)
                    if not np.any(valid_hit):
                        continue
                    raw_hit = np.where(valid_hit, np.minimum(penetration * inv_soft_width, 1.0) * blocker_conf, 0.0)
                    if max_t is not None and inv_fade_w is not None:
                        fade = np.clip((max_t - penetration) * inv_fade_w, 0.0, 1.0)
                        cand = valid_hit & (penetration < max_t)
                        if np.any(cand):
                            sy = np.clip(np.rint(map_y[cand]).astype(np.intp), 0, h - 1)
                            sx = np.clip(np.rint(map_x[cand]).astype(np.intp), 0, w - 1)
                            near_d = depth_f32[sy, sx]
                            near_pen = (qz[cand] - bias_map[cand]) - near_d
                            cliff_diff = np.abs(sampled[cand] - near_d)
                            phantom = (
                                ((cliff_diff > np.maximum(0.06 * near_d, 0.05)) & (near_pen <= 0.0))
                                | ((cliff_diff > max_t * 0.5) & (near_pen >= max_t))
                                | ((step[cand] < 0.015) & (cliff_diff > np.maximum(0.04 * near_d, 0.03)))
                            )
                            f_c = fade[cand]
                            if blocker_w_map is not None:
                                local_t = np.minimum(max_t, 1.15 * blocker_w_map[sy, sx] + 0.04 * near_d)
                                f_w = np.clip((local_t - penetration[cand]) / np.maximum(local_t * 0.35, 1e-4), 0.0, 1.0)
                                f_c = np.minimum(f_c, f_w)
                            if np.any(phantom):
                                f_c[phantom] = 0.0
                            fade[cand] = f_c
                        raw_hit *= fade
                    if bound_unseen_depth:
                        raw_hit *= surface_support(penetration, sampled)
                    hit_mask = raw_hit > 0.15
                    blk_acc = np.where(hit_mask, np.minimum(blk_acc, step), blk_acc)
                    pen_acc = np.where(hit_mask, np.maximum(pen_acc, penetration), pen_acc)
                    bd_acc = np.where(hit_mask, np.minimum(bd_acc, sampled), bd_acc)
                    vis_acc = np.minimum(vis_acc, 1.0 - raw_hit)
                    if not np.any(vis_acc > 0.02):
                        break
            else:
                ys_m, xs_m = np.where(mask)
                n_pts = len(ys_m)
                if n_pts == 0:
                    return
                ox_m, oy_m, oz_m = ox[ys_m, xs_m], oy[ys_m, xs_m], oz[ys_m, xs_m]
                dx_m, dy_m, dz_m = dx[ys_m, xs_m], dy[ys_m, xs_m], dz[ys_m, xs_m]
                jit_m = jitter[ys_m, xs_m]
                bias_m = bias_map[ys_m, xs_m]
                inv_sw_m = inv_soft_width[ys_m, xs_m]
                vis_m = vis_acc[ys_m, xs_m]
                blk_m = blk_acc[ys_m, xs_m]
                pen_m = pen_acc[ys_m, xs_m]
                bd_m = bd_acc[ys_m, xs_m]

                # Reshape masked rays into (rows_blk, w) blocks so cv2.remap stays within SHRT_MAX bounds.
                pad_n = ((n_pts + w - 1) // w) * w
                mx_buf = np.zeros(pad_n, dtype=np.float32)
                my_buf = np.zeros(pad_n, dtype=np.float32)
                rows_blk = pad_n // w
                for base_u in base_u_list:
                    u_step = np.clip(np.float32(base_u) + jit_m, 0.02, 0.98)
                    step = u_step * np.power(u_step, 0.8, dtype=np.float32)
                    qz = oz_m + dz_m * step
                    safe_z = np.maximum(qz, 1e-5)
                    inv_z = np.float32(1.0) / safe_z
                    mx = fx * (ox_m + dx_m * step) * inv_z + cx
                    my = cy - fy * (oy_m + dy_m * step) * inv_z
                    mx_buf[:n_pts] = mx
                    my_buf[:n_pts] = my
                    sampled, blocker_conf = sample_depth(mx_buf.reshape(rows_blk, w), my_buf.reshape(rows_blk, w))
                    vis_m, blk_m, pen_m, bd_m = _evaluate_masked_step(
                        mx, my, qz, step, sampled.ravel()[:n_pts], blocker_conf.ravel()[:n_pts],
                        bias_m, inv_sw_m, vis_m, blk_m, pen_m, bd_m,
                    )
                vis_acc[ys_m, xs_m] = vis_m
                blk_acc[ys_m, xs_m] = blk_m
                pen_acc[ys_m, xs_m] = pen_m
                bd_acc[ys_m, xs_m] = bd_m

        if bool(settings.shadow_adaptive_sampling) and n_steps >= 16:
            coarse_steps = step_base[::2]
            fine_steps = step_base[1::2]
            _march_steps(coarse_steps)
            in_penumbra = (vis_acc > 0.02) & (vis_acc < 0.98)
            shadow_edge = cv2.dilate((vis_acc < 0.98).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            near_shadow_lit = shadow_edge & (vis_acc > 0.02)
            _march_steps(fine_steps, mask=(in_penumbra | near_shadow_lit))
        else:
            _march_steps(step_base)
        return vis_acc, blk_acc, pen_acc, bd_acc

    def _march_single_direction_hiz(ray_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Hi-Z min-max depth pyramid marcher (64-128 effective steps) eliminating thin-blocker tunneling."""
        assert hiz_pyr is not None
        dx = (ray_dir[..., 0] * max_distance).astype(np.float32)
        dy = (ray_dir[..., 1] * max_distance).astype(np.float32)
        dz = (ray_dir[..., 2] * max_distance).astype(np.float32)
        vis_acc = np.ones((h, w), np.float32)
        blk_acc = np.full((h, w), 1.0, np.float32)
        pen_acc = np.zeros((h, w), np.float32)
        bd_acc = np.full((h, w), np.inf, np.float32)

        sub_k = 4
        n_seg = max(8, n_hiz_steps // sub_k)
        u_bounds = np.linspace(0.012, 0.96, n_seg + 1, dtype=np.float32)
        step_bounds = np.power(u_bounds, 1.45, dtype=np.float32)
        sub_fracs = (np.arange(sub_k, dtype=np.float32) + 0.5) / float(sub_k)
        max_lvl = len(hiz_pyr) - 1

        def _proj(st: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            qz = oz + dz * st
            inv_z = np.float32(1.0) / np.maximum(qz, 1e-5)
            mx = fx * (ox + dx * st) * inv_z + cx
            my = cy - fy * (oy + dy * st) * inv_z
            return mx, my, qz

        mx_a, my_a, qz_a = _proj(step_bounds[0])
        for m in range(n_seg):
            sa = step_bounds[m]
            sb = step_bounds[m + 1]
            mx_b, my_b, qz_b = _proj(sb)

            in_bounds = (
                (vis_acc > 0.02)
                & ((qz_a > 0.0) | (qz_b > 0.0))
                & (np.maximum(mx_a, mx_b) >= 0.0) & (np.minimum(mx_a, mx_b) < float(w))
                & (np.maximum(my_a, my_b) >= 0.0) & (np.minimum(my_a, my_b) < float(h))
            )
            if not np.any(in_bounds):
                mx_a, my_a, qz_a = mx_b, my_b, qz_b
                continue

            mx_mid = 0.5 * (mx_a + mx_b)
            my_mid = 0.5 * (my_a + my_b)
            qz_hi = np.maximum(qz_a, qz_b)
            span_px = np.maximum(np.abs(mx_b - mx_a), np.abs(my_b - my_a))

            # Conservative 3x3 min-depth pyramid test keyed to each ray's screen-space segment span.
            z_tile_min = np.full((h, w), np.float32(1e9), dtype=np.float32)
            for lvl in range(1, max_lvl + 1):
                lo_s = 0.0 if lvl == 1 else float(1 << (lvl - 1))
                hi_s = float(1 << lvl)
                sel = in_bounds & (span_px > lo_s) & (span_px <= hi_s if lvl < max_lvl else True)
                if not np.any(sel):
                    continue
                pyr_lvl = hiz_pyr[lvl]
                ph, pw = pyr_lvl.shape
                ix = np.clip(np.floor(mx_mid[sel] / float(1 << lvl)).astype(np.intp), 0, pw - 1)
                iy = np.clip(np.floor(my_mid[sel] / float(1 << lvl)).astype(np.intp), 0, ph - 1)
                z_tile_min[sel] = pyr_lvl[iy, ix]

            cand_seg = in_bounds & ((qz_hi - bias_map) > z_tile_min)
            if np.any(cand_seg):
                ys_s, xs_s = np.where(cand_seg)
                n_pts = len(ys_s)
                ox_m, oy_m, oz_m = ox[ys_s, xs_s], oy[ys_s, xs_s], oz[ys_s, xs_s]
                dx_m, dy_m, dz_m = dx[ys_s, xs_s], dy[ys_s, xs_s], dz[ys_s, xs_s]
                bias_m = bias_map[ys_s, xs_s]
                inv_sw_m = inv_soft_width[ys_s, xs_s]
                vis_m = vis_acc[ys_s, xs_s]
                blk_m = blk_acc[ys_s, xs_s]
                pen_m = pen_acc[ys_s, xs_s]
                bd_m = bd_acc[ys_s, xs_s]
                jit_s = (bayer[ys_s, xs_s] - 0.375) / float(sub_k) * 0.65

                pad_n = ((n_pts + w - 1) // w) * w
                mx_buf = np.zeros(pad_n, dtype=np.float32)
                my_buf = np.zeros(pad_n, dtype=np.float32)
                rows_blk = pad_n // w
                ua, ub = u_bounds[m], u_bounds[m + 1]
                for frac in sub_fracs:
                    u_sub = np.clip(ua + (frac + jit_s) * (ub - ua), np.float32(0.008), np.float32(0.98))
                    st = np.power(u_sub, 1.45, dtype=np.float32)
                    qz = oz_m + dz_m * st
                    inv_z = np.float32(1.0) / np.maximum(qz, 1e-5)
                    mx = fx * (ox_m + dx_m * st) * inv_z + cx
                    my = cy - fy * (oy_m + dy_m * st) * inv_z
                    mx_buf[:n_pts] = mx
                    my_buf[:n_pts] = my
                    sampled, blocker_conf = sample_depth(mx_buf.reshape(rows_blk, w), my_buf.reshape(rows_blk, w))
                    vis_m, blk_m, pen_m, bd_m = _evaluate_masked_step(
                        mx, my, qz, st, sampled.ravel()[:n_pts], blocker_conf.ravel()[:n_pts],
                        bias_m, inv_sw_m, vis_m, blk_m, pen_m, bd_m,
                    )
                vis_acc[ys_s, xs_s] = vis_m
                blk_acc[ys_s, xs_s] = blk_m
                pen_acc[ys_s, xs_s] = pen_m
                bd_acc[ys_s, xs_s] = bd_m

            mx_a, my_a, qz_a = mx_b, my_b, qz_b
        return vis_acc, blk_acc, pen_acc, bd_acc

    def _march_contact_pass(ray_dir: np.ndarray, r_subj_val: float) -> tuple[np.ndarray, np.ndarray]:
        """Fine 8-step near-field contact shadow pass over first 0.05 * R_subject."""
        c_dist = np.minimum(max_distance, np.float32(0.05 * max(r_subj_val, 0.25))).astype(np.float32)
        cdx = (ray_dir[..., 0] * c_dist).astype(np.float32)
        cdy = (ray_dir[..., 1] * c_dist).astype(np.float32)
        cdz = (ray_dir[..., 2] * c_dist).astype(np.float32)
        c_bias = (base_bias * (0.45 + 1.2 * (grazing * grazing)) * conf_factor + 0.75 * cont_dz).astype(np.float32)
        c_offset = (base_bias * (0.60 + 0.80 * (grazing * grazing))).astype(np.float32)
        cox = (points[..., 0] + normals[..., 0] * c_offset).astype(np.float32)
        coy = (points[..., 1] + normals[..., 1] * c_offset).astype(np.float32)
        coz = (points[..., 2] + normals[..., 2] * c_offset).astype(np.float32)
        c_inv_sw = (1.0 / np.maximum(c_bias * 2.5, 1e-4)).astype(np.float32)
        vis_c = np.ones((h, w), np.float32)
        bd_c = np.full((h, w), np.inf, np.float32)
        for s_frac in np.linspace(0.125, 1.0, 8, dtype=np.float32):
            u_c = np.clip(s_frac + (bayer - 0.375) * np.float32(0.08), np.float32(0.05), np.float32(1.0))
            qz = coz + cdz * u_c
            inv_z = np.float32(1.0) / np.maximum(qz, 1e-5)
            mx = fx * (cox + cdx * u_c) * inv_z + cx
            my = cy - fy * (coy + cdy * u_c) * inv_z
            sampled, blocker_conf = sample_depth(mx, my)
            inside = (mx >= 1.0) & (mx < (w - 1)) & (my >= 1.0) & (my < (h - 1)) & (qz > 0.0) & (sampled > 0.0)
            pen = (qz - c_bias) - sampled
            vh = inside & (pen > 0.0) & (pen < c_dist * 1.5 + c_bias)
            if not np.any(vh):
                continue
            rh = np.where(vh, np.minimum(pen * c_inv_sw, 1.0) * blocker_conf, 0.0)
            bd_c = np.where(rh > 0.15, np.minimum(bd_c, sampled), bd_c)
            vis_c = np.minimum(vis_c, 1.0 - rh)
        return vis_c, bd_c

    march_fn = _march_single_direction_hiz if use_hiz else _march_single_direction

    if use_area_samples:
        ref_up = np.where(
            np.abs(direction[..., 1:2]) < 0.9,
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )
        u_ax = np.cross(ref_up, direction)
        u_ax /= np.maximum(np.linalg.norm(u_ax, axis=-1, keepdims=True), 1e-8)
        v_ax = np.cross(direction, u_ax)
        tan_alpha = np.clip(float(light_radius) / np.maximum(max_distance, 0.25), 0.0, 0.30)[..., None].astype(np.float32)

        vis_sum = np.zeros((h, w), np.float32)
        blk_sum = np.zeros((h, w), np.float32)
        pen_sum = np.zeros((h, w), np.float32)
        bd_min = np.full((h, w), np.inf, np.float32)
        for k in range(k_area):
            r_k = np.float32(np.sqrt((k + 0.5) / k_area))
            theta_k = (k * 2.39996323 + bayer * (2.0 * np.pi))[..., None].astype(np.float32)
            dir_k = direction + tan_alpha * r_k * (np.cos(theta_k) * u_ax + np.sin(theta_k) * v_ax)
            dir_k /= np.maximum(np.linalg.norm(dir_k, axis=-1, keepdims=True), 1e-8)
            vk, bk, pk, bdk = march_fn(dir_k)
            vis_sum += vk
            blk_sum += bk
            pen_sum += pk
            bd_min = np.minimum(bd_min, bdk)
        visibility = (vis_sum / float(k_area)).astype(np.float32)
        blocker_step = (blk_sum / float(k_area)).astype(np.float32)
        max_penetration = (pen_sum / float(k_area)).astype(np.float32)
        blocker_depth = bd_min
    else:
        visibility, blocker_step, max_penetration, blocker_depth = march_fn(direction)

    vis_out = visibility
    for _ in range(max(1, int(settings.shadow_smooth_passes))):
        vis_out = _smooth_visibility_edge_aware(vis_out, depth_f32)
    if float(light_radius) > 0.0 and np.any(vis_out < 0.99):
        if bool(getattr(settings, "shadow_pcss_projected", False)):
            has_blk = np.isfinite(blocker_depth) & (blocker_depth > 1e-3) & (blocker_depth < depth_f32)
            d_blk = np.where(has_blk, blocker_depth, depth_f32)
            w_world = float(light_radius) * np.maximum(depth_f32 - d_blk, 0.0) / np.maximum(d_blk, 1e-3)
            pen_raw = (w_world * (float(camera.fx) / np.maximum(depth_f32, 1e-3))).astype(np.float32)
            penumbra_px = np.clip(cv2.dilate(pen_raw, np.ones((7, 7), dtype=np.uint8)), 0.0, 18.0)
        else:
            # Blocker-to-receiver gap controls PCSS penumbra width, including physical depth separation
            # across foreground-to-background cliffs so background borders don't catch tight dark ink halos.
            gap_ratio = blocker_step / np.maximum(1.0 - blocker_step, 0.15)
            depth_gap_ratio = max_penetration / np.maximum(depth_f32 * 0.45, 0.25)
            eff_gap = np.maximum(gap_ratio, depth_gap_ratio)
            penumbra_scale = 22.0 / (max(1.0, 0.65 * np.sqrt(float(k_area))) if use_area_samples else 1.0)
            penumbra_px = np.clip(float(light_radius) * eff_gap * penumbra_scale, 0.0, 14.0)
        vis_out = _pcss_penumbra_smooth(vis_out, depth_f32, penumbra_px)
    if bool(getattr(settings, "shadow_contact_pass", False)):
        if r_subject is not None:
            r_subj_val = float(r_subject)
        else:
            valid_c = depth_f32 > 0
            r_subj_val = 0.75 * float(np.median(depth_f32[valid_c])) if np.any(valid_c) else 1.0
        vis_contact, _ = _march_contact_pass(direction, r_subj_val)
        vis_out = np.minimum(vis_out, vis_contact).astype(np.float32)
    if depth_confidence is not None:
        # Soften false deep shadow halos on uncertain occlusion/silhouette depth pixels.
        occ_floor = np.where(depth_confidence < 0.25, np.clip(1.0 - depth_confidence * 3.0, 0.25, 0.75), 0.0).astype(np.float32)
        vis_out = np.maximum(vis_out, occ_floor)
    if os.environ.get("RELIGHT_ABLATE_NO_SHADOW_FLOORS") != "1":
        uncert_gate = (
            (1.0 - np.clip(depth_confidence.astype(np.float32, copy=False), 0.0, 1.0))
            if (conf_gated_floors and depth_confidence is not None)
            else (np.full((h, w), 0.55, dtype=np.float32) if conf_gated_floors else np.ones((h, w), dtype=np.float32))
        )
        if np.any(fg_rim_w > 0.05):
            # Prevent curved foreground silhouette lips (e.g. fingers overlooking a distant backdrop
            # or curved limbs next to raised watches) from catching harsh dark shadow markings.
            sil_floor = (np.clip(fg_rim_w * (0.68 + 0.22 * grazing), 0.0, 0.88) * uncert_gate).astype(np.float32)
            vis_out = np.maximum(vis_out, sil_floor)
        if float(light_radius) >= 0.12:
            # Under soft extended studio lights, near-field shallow self-occlusion on curved organic surfaces
            # or foreground-on-foreground relief (e.g. wrist/strap/knuckles onto fingers, vs cast shadows onto
            # distant walls/floors) wraps smoothly instead of stamping dark blotches across fingertips/crevices.
            curved_fg = np.clip((0.92 - np.abs(normals[..., 2])) / 0.35, 0.0, 1.0)
            near_self = np.clip((0.18 - blocker_step) / 0.15, 0.0, 1.0)
            wrap_floor = curved_fg * near_self * min(float(light_radius) * 2.2, 0.65)
            valid_d_vis = depth_f32 > 0
            if np.any(valid_d_vis):
                d_lo_ref, d_hi_ref = np.quantile(depth_f32[valid_d_vis], [0.15, 0.88])
                span_d = float(d_hi_ref - d_lo_ref)
                if span_d > 0.35 * max(float(d_lo_ref), 0.5):
                    # Connected foreground manifold elevation: 0 on distant walls/floors, -> 1 on foreground hands/objects.
                    fg_elev = np.clip((float(d_hi_ref) - depth_f32) / max(span_d, 0.25), 0.0, 1.0)
                    # Broad foreground self-occlusion relief (watch->finger, finger->finger) vs long room wall cast.
                    close_occl = np.clip((0.58 - blocker_step) / 0.36, 0.0, 1.0)
                    fg_self_floor = np.clip(fg_elev * close_occl * min(float(light_radius) * 3.5, 0.88), 0.0, 0.88)
                    wrap_floor = np.maximum(wrap_floor, fg_self_floor)
            if organic_receiver_mask is not None:
                org_w = np.clip(np.asarray(organic_receiver_mask, dtype=np.float32), 0.0, 1.0)
                org_floor = np.clip(org_w * min(float(light_radius) * 3.2, 0.86), 0.0, 0.86)
                wrap_floor = np.maximum(wrap_floor, org_floor)
            vis_out = np.maximum(vis_out, (wrap_floor * uncert_gate).astype(np.float32))
    return vis_out


def compute_coarse_pair_visibility(
    r_pts: np.ndarray,
    e_pts: np.ndarray,
    depth: np.ndarray,
    camera: CameraModel,
    active_mask: np.ndarray | None = None,
    *,
    n_steps: int = 8,
    bias_scale: float = 0.03,
) -> np.ndarray:
    """Estimate coarse visibility in [0, 1] between receiver points (R, 3) and emitter points (E, 3)."""
    nr = r_pts.shape[0]
    ne = e_pts.shape[0]
    if nr == 0 or ne == 0:
        return np.ones((nr, ne), dtype=np.float32)

    depth_f32 = np.asarray(depth, dtype=np.float32)
    h, w = depth_f32.shape
    vis = np.ones((nr, ne), dtype=np.float32)
    if active_mask is None:
        r_idx, e_idx = np.meshgrid(np.arange(nr), np.arange(ne), indexing="ij")
        r_idx = r_idx.ravel()
        e_idx = e_idx.ravel()
    else:
        r_idx, e_idx = np.where(active_mask)
    if r_idx.size == 0:
        return vis

    rp = r_pts[r_idx].astype(np.float32)
    ep = e_pts[e_idx].astype(np.float32)
    delta = ep - rp
    dist = np.linalg.norm(delta, axis=-1)
    bias = np.maximum(np.float32(bias_scale) * rp[:, 2], np.float32(0.02))
    inv_soft = np.float32(1.0) / np.maximum(bias * np.float32(2.0), np.float32(1e-3))

    fx = np.float32(camera.fx)
    fy = np.float32(camera.fy)
    cx = np.float32(camera.cx)
    cy = np.float32(camera.cy)

    v_pair = np.ones(r_idx.size, dtype=np.float32)
    for frac in np.linspace(0.15, 0.85, max(2, int(n_steps)), dtype=np.float32):
        q = rp + delta * frac
        qz = q[:, 2]
        safe_z = np.maximum(qz, np.float32(1e-4))
        ix = np.rint(fx * q[:, 0] / safe_z + cx).astype(np.intp)
        iy = np.rint(cy - fy * q[:, 1] / safe_z).astype(np.intp)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h) & (qz > 0.0) & (dist > bias * 2.0)
        ix_c = np.clip(ix, 0, w - 1)
        iy_c = np.clip(iy, 0, h - 1)
        sampled = depth_f32[iy_c, ix_c]
        pen = (qz - bias) - sampled
        hit = inside & (sampled > 0.0) & (pen > 0.0) & (pen < 0.75 * safe_z)
        if np.any(hit):
            occ = np.where(hit, np.minimum(pen * inv_soft, 1.0), 0.0)
            v_pair = np.minimum(v_pair, 1.0 - occ)
    vis[r_idx, e_idx] = v_pair
    return vis


def scene_shadow_visibility(scene: SceneBuffers, camera: CameraModel, points: np.ndarray,
                            normals: np.ndarray, light_positions: np.ndarray | None,
                            directional_vectors: np.ndarray | None,
                            settings: EngineSettings,
                            light_radius: float = 0.0) -> np.ndarray:
    h, w = scene.depth.shape
    org_mask = np.zeros((h, w), dtype=np.float32)
    if scene.subsurface is not None and not bool(scene.material_metadata.get("skin_subsurface_auto", False)):
        org_mask = np.clip(np.asarray(scene.subsurface, dtype=np.float32) * 2.0, 0.0, 1.0)
    org_arg = org_mask if np.any(org_mask > 1e-3) else None

    r_subj = None
    if bool(getattr(settings, "shadow_contact_pass", False)):
        from .geometry import estimate_subject_bounding_sphere
        _, r_subj, _, _ = estimate_subject_bounding_sphere(scene, points=points, camera=camera)
    blocker_confidence = scene.depth_confidence
    if scene.geometry_confidence is not None:
        blocker_confidence = np.minimum(blocker_confidence, scene.geometry_confidence)

    if light_positions is not None:
        vec = light_positions - points
        dist = np.linalg.norm(vec, axis=-1)
        vis = ray_visibility(
            points, normals, scene.depth, camera, vec, dist,
            scene.depth_kind, settings, light_radius=light_radius,
            depth_confidence=blocker_confidence,
            organic_receiver_mask=org_arg,
            r_subject=r_subj,
        )
    else:
        assert directional_vectors is not None
        bias = settings.shadow_bias_metric if scene.depth_kind == 'metric' else settings.shadow_bias_relative
        valid = scene.depth > 0
        if np.any(valid):
            valid_points = points[valid]
            scene_diag = max(float(np.linalg.norm(np.max(valid_points, axis=0) - np.min(valid_points, axis=0))), 1.0)
            z_min = float(np.min(scene.depth[valid]))
            z_max = float(np.max(scene.depth[valid]))
        else:
            scene_diag = 1.0
            z_min, z_max = 0.0, 1.0
        direction = directional_vectors / np.maximum(np.linalg.norm(directional_vectors, axis=-1, keepdims=True), 1e-8)
        dz = direction[..., 2]
        max_dist = np.full((h, w), scene_diag, np.float32)
        toward_cam = dz < -1e-4
        away_cam = dz > 1e-4
        if np.any(toward_cam):
            t_exit_near = np.maximum((points[..., 2] - z_min) / np.maximum(-dz, 1e-4), 0.0) + 4.0 * bias
            max_dist = np.where(toward_cam, np.minimum(max_dist, t_exit_near), max_dist)
        if np.any(away_cam):
            t_exit_far = np.maximum((z_max - points[..., 2]) / np.maximum(dz, 1e-4), 0.0) + 4.0 * bias
            max_dist = np.where(away_cam, np.minimum(max_dist, t_exit_far), max_dist)
        max_dist = np.maximum(max_dist, 4.0 * bias)
        vis = ray_visibility(
            points, normals, scene.depth, camera, directional_vectors, max_dist,
            scene.depth_kind, settings, light_radius=light_radius,
            depth_confidence=blocker_confidence,
            organic_receiver_mask=org_arg,
            r_subject=r_subj,
            bound_unseen_depth=scene.has_inferred_depth and settings.shadow_max_thickness is None,
        )

    if getattr(settings, "protect_sky", True):
        from .scene_policy import detect_sky_horizon_mask
        sky_w = detect_sky_horizon_mask(scene)
        if np.any(sky_w > 1e-4):
            vis = (vis * (1.0 - sky_w) + sky_w).astype(np.float32)
    return vis
