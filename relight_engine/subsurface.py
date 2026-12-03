"""Screen-space Burley normalized-diffusion SSS and thin-object transmission."""
from __future__ import annotations

import math
import numpy as np

from .contracts import CameraModel, EngineSettings, LightingRig, SceneBuffers


def _burley_1d_weights(offsets: np.ndarray, d_px: float) -> np.ndarray:
    """Evaluate 1D normalized diffusion profile weights for integer pixel offsets.

    Uses the Christensen-Burley (2015) normalized diffusion profile integrated cleanly
    over pixel width via annular factor `exp(-r/d) + exp(-r/(3d))`, with exact finite
    treatment at `r = 0` so uniform fields normalize to 1.0 without blowout.
    """
    r = np.abs(offsets.astype(np.float64))
    d = max(float(d_px), 0.15)
    # Regularize r -> max(r, 0.35) only when evaluating 1/r or directly sample
    # the annular density `R(r)*2*pi*r = (exp(-r/d) + exp(-r/(3d))) / (4*d)`.
    w = (np.exp(-r / d) + np.exp(-r / (3.0 * d))) / (4.0 * d)
    # Center bin concentrates inner sub-pixel singularity weight smoothly.
    w = np.where(r < 0.5, w * 1.35, w)
    w_sum = float(np.sum(w))
    return (w / max(w_sum, 1e-12)).astype(np.float32)


def _separable_depth_aware_burley_pass(
    channel: np.ndarray,
    depth: np.ndarray,
    d_px: float,
    depth_tol: float,
) -> np.ndarray:
    """Apply depth-bilateral separable Burley blur along rows then columns."""
    h, w = channel.shape
    radius = int(min(max(math.ceil(3.2 * float(d_px)), 1), 24))
    if radius < 1 or float(d_px) <= 0.15:
        return channel.astype(np.float32, copy=True)

    offsets = np.arange(-radius, radius + 1, dtype=np.int32)
    spatial = _burley_1d_weights(offsets, d_px)
    inv_2sig2 = 0.5 / max(float(depth_tol) ** 2, 1e-6)
    valid0 = depth > 0

    # Horizontal pass
    acc_h = np.zeros((h, w), dtype=np.float32)
    wsum_h = np.zeros((h, w), dtype=np.float32)
    for idx, dx in enumerate(offsets):
        sw = float(spatial[idx])
        if sw <= 1e-6:
            continue
        if dx == 0:
            acc_h += sw * channel
            wsum_h += sw
            continue
        c_sh = np.roll(channel, -int(dx), axis=1)
        d_sh = np.roll(depth, -int(dx), axis=1)
        val = valid0 & (d_sh > 0)
        if dx > 0:
            val[:, -int(dx):] = False
        else:
            val[:, :-int(dx)] = False
        dz = d_sh - depth
        dw = np.where(val, np.exp(-(dz * dz) * inv_2sig2), 0.0).astype(np.float32)
        wt = sw * dw
        acc_h += wt * c_sh
        wsum_h += wt
    pass_h = np.where(wsum_h > 1e-6, acc_h / np.maximum(wsum_h, 1e-6), channel).astype(np.float32)

    # Vertical pass
    acc_v = np.zeros((h, w), dtype=np.float32)
    wsum_v = np.zeros((h, w), dtype=np.float32)
    for idx, dy in enumerate(offsets):
        sw = float(spatial[idx])
        if sw <= 1e-6:
            continue
        if dy == 0:
            acc_v += sw * pass_h
            wsum_v += sw
            continue
        c_sh = np.roll(pass_h, -int(dy), axis=0)
        d_sh = np.roll(depth, -int(dy), axis=0)
        val = valid0 & (d_sh > 0)
        if dy > 0:
            val[-int(dy):, :] = False
        else:
            val[:-int(dy), :] = False
        dz = d_sh - depth
        dw = np.where(val, np.exp(-(dz * dz) * inv_2sig2), 0.0).astype(np.float32)
        wt = sw * dw
        acc_v += wt * c_sh
        wsum_v += wt
    return np.where(wsum_v > 1e-6, acc_v / np.maximum(wsum_v, 1e-6), pass_h).astype(np.float32)


def compute_burley_ssss(
    irradiance: np.ndarray,
    depth: np.ndarray,
    subsurface: np.ndarray,
    *,
    r_subject: float = 1.0,
    camera: CameraModel | None = None,
    width_scale: float = 1.0,
    channel_widths: tuple[float, float, float] = (1.0, 0.35, 0.14),
    channel_blend: tuple[float, float, float] = (0.85, 0.32, 0.10),
) -> np.ndarray:
    """Apply depth-aware screen-space Burley normalized diffusion per color channel.

    Widths are widest in red and narrowest in blue so subsurface terminators
    scatter warm hemoglobin tones across `N.L = 0` without blowing out highlights
    and leaving `subsurface == 0` pixels bit-identical.
    """
    sss = np.clip(np.asarray(subsurface, dtype=np.float32), 0.0, 1.0)
    if float(width_scale) <= 0.0 or not np.any(sss > 1e-5):
        return irradiance.astype(np.float32, copy=False)

    d_arr = np.asarray(depth, dtype=np.float32)
    valid = d_arr > 0
    if not np.any(valid):
        return irradiance.astype(np.float32, copy=False)

    z_med = max(float(np.median(d_arr[valid])), 1e-3)
    h, w = d_arr.shape
    fx = float(camera.fx) if camera is not None else float(max(h, w))
    # Artistic diffusion mean-free-path scaled by subject radius R_subject.
    base_px = float(np.clip(0.025 * max(float(r_subject), 0.25) * fx / z_med * float(width_scale), 1.5, 20.0))
    depth_tol = max(0.10 * max(float(r_subject), 0.25), 0.03 * z_med)

    irrad_f = np.asarray(irradiance, dtype=np.float32)
    out = irrad_f.copy()
    for ch in range(3):
        d_px_c = max(base_px * float(channel_widths[ch]), 0.35)
        blurred_c = _separable_depth_aware_burley_pass(irrad_f[..., ch], d_arr, d_px_c, depth_tol)
        mix_w = np.clip(sss * float(channel_blend[ch]), 0.0, 0.92).astype(np.float32)
        out[..., ch] = irrad_f[..., ch] * (1.0 - mix_w) + blurred_c * mix_w

    # Strict zero-gate guarantee where subsurface == 0.
    zero_gate = sss <= 1e-5
    if np.any(zero_gate):
        out[zero_gate] = irrad_f[zero_gate]
    return np.maximum(out, 0.0).astype(np.float32)


def _estimate_back_thickness_along_neg_normal(
    depth: np.ndarray,
    normals: np.ndarray,
    camera: CameraModel,
    *,
    r_subject: float,
    active_mask: np.ndarray,
    max_steps: int = 16,
) -> np.ndarray:
    """Estimate local world thickness by marching in screen space along projected `-N`."""
    h, w = depth.shape
    thick_default = np.full((h, w), max(4.0 * float(r_subject), 2.0), dtype=np.float32)
    if not np.any(active_mask):
        return thick_default

    valid = depth > 0
    z_med = max(float(np.median(depth[valid])) if np.any(valid) else 1.0, 1e-3)
    # Screen direction of -N: camera X is +col, camera Y is -row.
    neg_n = -normals
    dx_n = neg_n[..., 0]
    dy_n = -neg_n[..., 1]
    n2_len = np.hypot(dx_n, dy_n)
    step_x = np.where(n2_len > 1e-4, dx_n / np.maximum(n2_len, 1e-4), 0.0).astype(np.float32)
    step_y = np.where(n2_len > 1e-4, dy_n / np.maximum(n2_len, 1e-4), 0.0).astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px_per_unit = float(camera.fx) / np.maximum(depth, 1e-3)
    step_px = np.clip(0.018 * max(float(r_subject), 0.25) * px_per_unit, 1.0, 6.0).astype(np.float32)
    depth_jump_thresh = max(0.14 * max(float(r_subject), 0.25), 0.06 * z_med)

    thickness = thick_default.copy()
    found = np.zeros((h, w), dtype=bool)
    for k in range(1, max_steps + 1):
        sx = np.rint(xx + step_x * step_px * float(k)).astype(np.int32)
        sy = np.rint(yy + step_y * step_px * float(k)).astype(np.int32)
        in_bounds = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
        sx_c = np.clip(sx, 0, w - 1)
        sy_c = np.clip(sy, 0, h - 1)
        z_s = depth[sy_c, sx_c]
        exit_sil = (~in_bounds) | (z_s <= 0.0) | ((z_s - depth) > depth_jump_thresh)
        hit_now = active_mask & (~found) & exit_sil
        if np.any(hit_now):
            # Convert pixel chord length + normal foreshortening into world thickness.
            chord_px = float(k) * step_px[hit_now]
            chord_world = chord_px * depth[hit_now] / max(float(camera.fx), 1.0)
            # Foreshortening: perpendicular slab has |n_xy| ~ 0 -> thick; grazing rim has |n_xy| ~ 1 -> thin.
            cos_view = np.clip(np.abs(normals[hit_now, 2]), 0.15, 1.0)
            est_t = chord_world / np.maximum(n2_len[hit_now], 0.20) * (0.65 + 0.35 * cos_view)
            thickness[hit_now] = np.maximum(est_t, 0.01).astype(np.float32)
            found |= hit_now
    return thickness


def compute_ssss_transmission(
    scene: SceneBuffers,
    camera: CameraModel,
    points: np.ndarray,
    normals: np.ndarray,
    rig: LightingRig,
    subsurface: np.ndarray,
    settings: EngineSettings,
    *,
    r_subject: float = 1.0,
) -> np.ndarray:
    """Compute backlit thin-object subsurface transmission along `-N` (ears, nostrils, thin slabs)."""
    strength = float(getattr(settings, "ssss_transmission_strength", 0.35))
    sss = np.clip(np.asarray(subsurface, dtype=np.float32), 0.0, 1.0)
    h, w = scene.depth.shape
    if strength <= 0.0 or not rig.lights or not np.any(sss > 1e-5):
        return np.zeros((h, w, 3), dtype=np.float32)

    active = (scene.depth > 0) & (sss > 1e-5)
    thickness = _estimate_back_thickness_along_neg_normal(
        scene.depth, normals, camera, r_subject=r_subject, active_mask=active
    )
    # Thin structures (thickness small relative to 0.15 * R_subject) transmit backlit warmth.
    d_trans = max(0.12 * max(float(r_subject), 0.25), 0.04)
    trans_factor = np.where(active, np.exp(-thickness / d_trans), 0.0).astype(np.float32)
    if not np.any(trans_factor > 1e-4):
        return np.zeros((h, w, 3), dtype=np.float32)

    # Hemoglobin forward-scatter tint (dominant red, soft amber, negligible blue).
    tint = np.array([0.95, 0.28, 0.06], dtype=np.float32)[None, None, :]
    use_fixed_falloff = bool(getattr(settings, "fixed_subject_falloff", False))

    from .lighting import _relative_point_attenuation

    total = np.zeros((h, w, 3), dtype=np.float32)
    for light in rig.lights:
        if light.kind in ("hemisphere", "rim"):
            continue
        col = np.asarray(light.color, dtype=np.float32)[None, None, :]
        eff_str = (
            float(light.strength) / math.pi
            if (light.intensity_mode == "physical" and light.kind in ("point", "area", "spot", "ring"))
            else float(light.strength)
        )
        if light.kind == "directional":
            assert light.direction is not None
            d = np.asarray(light.direction, dtype=np.float32)
            d = d / max(float(np.linalg.norm(d)), 1e-8)
            ldir = np.broadcast_to(d, (h, w, 3))
            atten = np.full((h, w), eff_str, dtype=np.float32)
        else:
            assert light.position is not None
            lp = np.asarray(light.position, dtype=np.float32)
            vec = lp[None, None, :] - points
            dist = np.linalg.norm(vec, axis=-1)
            ldir = vec / np.maximum(dist[..., None], 1e-8)
            atten = _relative_point_attenuation(
                dist,
                scene,
                points,
                eff_str,
                fixed_subject_falloff=use_fixed_falloff,
                r_subject=r_subject,
            )
            if light.kind == "spot" and light.direction is not None:
                sd = np.asarray(light.direction, dtype=np.float32)
                sd = sd / max(float(np.linalg.norm(sd)), 1e-8)
                cos_t = np.sum((-ldir) * sd[None, None, :], axis=-1)
                cos_in = math.cos(math.radians(float(light.spot_inner_angle_deg)))
                cos_out = math.cos(math.radians(float(light.spot_outer_angle_deg)))
                t_c = np.clip((cos_t - cos_out) / max(cos_in - cos_out, 1e-5), 0.0, 1.0)
                atten = atten * (t_c * t_c * (3.0 - 2.0 * t_c)).astype(np.float32)

        # Back-facing coupling: highest when light sits behind surface (-N . L > 0).
        back_dot = np.clip(np.sum((-normals) * ldir, axis=-1) + 0.15, 0.0, 1.0).astype(np.float32)
        total += col * tint * (atten * trans_factor * back_dot * sss * strength)[..., None]

    total[~active] = 0.0
    return np.maximum(total, 0.0).astype(np.float32)
