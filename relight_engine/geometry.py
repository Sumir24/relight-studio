from __future__ import annotations

from collections import OrderedDict
import hashlib
import threading
import numpy as np

from .contracts import CameraModel, SceneBuffers

_GEOMETRY_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_AO_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_DEPTH_FUSION_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_GEOMETRY_CACHE_LOCK = threading.Lock()
_GEOMETRY_CACHE_MAX = 4


def _geom_digest(arr: np.ndarray | None) -> tuple | None:
    if arr is None:
        return None
    buf = np.ascontiguousarray(arr)
    return (buf.shape, str(buf.dtype), hashlib.blake2b(memoryview(buf), digest_size=16).digest())


def backproject_depth(depth: np.ndarray, camera: CameraModel) -> np.ndarray:
    """Back-project positive camera-Z depth into camera coordinates.

    Coordinates are +X right, +Y up and +Z forward/away from the camera.
    Relative depth remains relative: the returned point coordinates are not metres.
    """
    camera.validate()
    z = np.asarray(depth, dtype=np.float32)
    if z.ndim != 2 or min(z.shape, default=0) < 2:
        raise ValueError("depth must be a 2D array at least 2x2 pixels.")
    if not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError("depth must contain finite, non-negative values; zero denotes invalid depth.")

    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xx - camera.cx) * z / camera.fx
    y = (camera.cy - yy) * z / camera.fy
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _shifted(array: np.ndarray, offset: int, axis: int) -> np.ndarray:
    """Shift an array without allocating a padded copy; wrapped borders are masked."""
    return np.roll(array, offset, axis=axis)


def _axis_derivative(
    points: np.ndarray,
    log_depth: np.ndarray,
    valid: np.ndarray,
    axis: int,
    relative_edge_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a +axis tangent without differencing across a strong depth edge.

    Central differences are used in locally smooth regions. At a discontinuity,
    the one-sided tangent from the neighbour with the closest log-depth is used.
    The second return value indicates whether a valid tangent could be formed.
    """
    minus_points = _shifted(points, 1, axis)
    plus_points = _shifted(points, -1, axis)
    minus_log = _shifted(log_depth, 1, axis)
    plus_log = _shifted(log_depth, -1, axis)
    minus_valid = _shifted(valid, 1, axis).copy()
    plus_valid = _shifted(valid, -1, axis).copy()

    if axis == 1:
        minus_valid[:, 0] = False
        plus_valid[:, -1] = False
    elif axis == 0:
        minus_valid[0, :] = False
        plus_valid[-1, :] = False
    else:
        raise ValueError("axis must be 0 (rows) or 1 (columns).")

    delta_minus = np.abs(log_depth - minus_log)
    delta_plus = np.abs(log_depth - plus_log)
    both = valid & minus_valid & plus_valid
    central_ok = both & (np.maximum(delta_minus, delta_plus) <= relative_edge_threshold)
    choose_minus = minus_valid & (~plus_valid | (delta_minus <= delta_plus))

    central = (plus_points - minus_points) * 0.5
    one_sided_minus = points - minus_points
    one_sided_plus = plus_points - points
    derivative = np.where(
        central_ok[..., None],
        central,
        np.where(choose_minus[..., None], one_sided_minus, one_sided_plus),
    )
    has_neighbour = valid & (minus_valid | plus_valid)
    derivative[~has_neighbour] = 0.0
    return derivative.astype(np.float32), has_neighbour


def _log_depth_curvature(log_depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Return a second-difference edge/curvature signal in log-depth space."""
    curvature = np.zeros(log_depth.shape, dtype=np.float32)
    for axis in (0, 1):
        minus = _shifted(log_depth, 1, axis)
        plus = _shifted(log_depth, -1, axis)
        minus_valid = _shifted(valid, 1, axis).copy()
        plus_valid = _shifted(valid, -1, axis).copy()
        if axis == 0:
            minus_valid[0, :] = False
            plus_valid[-1, :] = False
        else:
            minus_valid[:, 0] = False
            plus_valid[:, -1] = False
        supported = valid & minus_valid & plus_valid
        second_difference = np.abs(plus + minus - 2.0 * log_depth)
        curvature = np.maximum(curvature, np.where(supported, second_difference, 0.0))
    return curvature


def _neighbour_support_fraction(valid: np.ndarray) -> np.ndarray:
    """Measure the fraction of in-image 4-neighbour samples that have valid depth."""
    left = _shifted(valid, 1, axis=1).copy()
    right = _shifted(valid, -1, axis=1).copy()
    up = _shifted(valid, 1, axis=0).copy()
    down = _shifted(valid, -1, axis=0).copy()
    left[:, 0] = False
    right[:, -1] = False
    up[0, :] = False
    down[-1, :] = False

    observed = (
        left.astype(np.float32)
        + right.astype(np.float32)
        + up.astype(np.float32)
        + down.astype(np.float32)
    )
    expected = np.full(valid.shape, 4.0, dtype=np.float32)
    expected[:, 0] -= 1.0
    expected[:, -1] -= 1.0
    expected[0, :] -= 1.0
    expected[-1, :] -= 1.0
    return np.divide(observed, expected, out=np.zeros_like(observed), where=expected > 0)


def estimate_normals(
    points: np.ndarray,
    depth: np.ndarray,
    depth_confidence: np.ndarray,
    *,
    relative_edge_threshold: float = 0.08,
    edge_decay: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate camera-space visible-surface normals and a heuristic reliability map.

    Tangents use central differences in smooth regions and one-sided differences
    near depth discontinuities, reducing cross-surface normal contamination.

    The returned confidence is NOT calibrated model uncertainty. It is the input
    depth-confidence prior multiplied by local depth-edge consistency and normal
    validity. Relative-depth inputs produce relative 2.5D geometry, not metric 3D.
    """
    points = np.asarray(points, dtype=np.float32)
    depth = np.asarray(depth, dtype=np.float32)
    depth_confidence = np.asarray(depth_confidence, dtype=np.float32)

    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape HxWx3.")
    if min(points.shape[:2], default=0) < 2:
        raise ValueError("points must be at least 2x2 pixels.")
    if depth.shape != points.shape[:2]:
        raise ValueError("depth must match points spatial dimensions.")
    if depth_confidence.shape != depth.shape:
        raise ValueError("depth_confidence must match depth dimensions.")
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError("depth must be finite and non-negative.")
    if not np.isfinite(points).all():
        raise ValueError("points must contain only finite values.")
    if not np.isfinite(depth_confidence).all() or np.any(depth_confidence < 0) or np.any(depth_confidence > 1):
        raise ValueError("depth_confidence must be finite and in [0,1].")
    if not (np.isfinite(relative_edge_threshold) and relative_edge_threshold >= 0):
        raise ValueError("relative_edge_threshold must be finite and non-negative.")
    if not (np.isfinite(edge_decay) and edge_decay >= 0):
        raise ValueError("edge_decay must be finite and non-negative.")

    valid = (depth > 0) & np.isfinite(points).all(axis=-1)
    log_depth = np.log(np.maximum(depth, 1e-6))

    gx, support_x = _axis_derivative(
        points, log_depth, valid, axis=1,
        relative_edge_threshold=relative_edge_threshold,
    )
    gy, support_y = _axis_derivative(
        points, log_depth, valid, axis=0,
        relative_edge_threshold=relative_edge_threshold,
    )

    raw_normals = np.cross(gx, gy)
    normal_length = np.linalg.norm(raw_normals, axis=-1, keepdims=True)
    normal_valid = (
        valid
        & support_x
        & support_y
        & (normal_length[..., 0] > 1e-8)
    )
    normals = raw_normals / np.maximum(normal_length, 1e-8)

    view_to_camera = -points / np.maximum(
        np.linalg.norm(points, axis=-1, keepdims=True), 1e-8
    )
    flip = np.sum(normals * view_to_camera, axis=-1, keepdims=True) < 0
    normals = np.where(flip, -normals, normals)

    curvature = _log_depth_curvature(log_depth, valid)
    edge_excess = np.maximum(curvature - relative_edge_threshold, 0.0)
    edge_consistency = np.exp(-edge_excess * edge_decay)

    # This is a reliability heuristic, not a probability or calibrated uncertainty.
    neighbour_support = _neighbour_support_fraction(valid)
    confidence = (
        np.clip(depth_confidence, 0.0, 1.0)
        * edge_consistency
        * neighbour_support
        * normal_valid.astype(np.float32)
    )

    fallback_normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    normals[~normal_valid] = fallback_normal
    return normals.astype(np.float32), np.clip(confidence, 0.0, 1.0).astype(np.float32)


def refine_depth_to_rgb_edges(
    depth: np.ndarray,
    rgb_srgb: np.ndarray,
    *,
    sigma: float = 3.5,
    eps_guide: float = 0.004,
) -> np.ndarray:
    """Multi-scale RGB-guided edge snap tightening blurry depth silhouettes onto crisp RGB edges."""
    from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

    d = np.asarray(depth, dtype=np.float32)
    valid = d > 0
    if not np.any(valid):
        return d
    guide = (
        0.299 * rgb_srgb[..., 0] + 0.587 * rgb_srgb[..., 1] + 0.114 * rgb_srgb[..., 2]
    ).astype(np.float32)

    def _guided_pass(src_d: np.ndarray, sig: float) -> np.ndarray:
        mean_i = gaussian_filter(guide, sig, mode='reflect')
        mean_ii = gaussian_filter(guide * guide, sig, mode='reflect')
        var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)
        mean_p = gaussian_filter(src_d, sig, mode='reflect')
        mean_pp = gaussian_filter(src_d * src_d, sig, mode='reflect')
        var_p = np.maximum(mean_pp - mean_p * mean_p, 0.0)
        mean_ip = gaussian_filter(guide * src_d, sig, mode='reflect')
        cov_ip = mean_ip - mean_i * mean_p
        a = cov_ip / (var_i + eps_guide)
        d_scale = max(float(np.median(src_d[valid])), 1e-3)
        geom_edge_support = np.clip(np.sqrt(var_p) / (0.015 * d_scale), 0.10, 1.0)
        a = a * geom_edge_support
        b = mean_p - a * mean_i
        return gaussian_filter(a, sig, mode='reflect') * guide + gaussian_filter(b, sig, mode='reflect')

    coarse = _guided_pass(d, float(sigma))
    fine = _guided_pass(coarse, max(1.2, float(sigma) * 0.4))
    refined = 0.45 * coarse + 0.55 * fine
    # Clamp strictly to local valid neighborhood bounds so guided filtering never overshoots.
    loc_min = minimum_filter(np.where(valid, d, np.inf), size=7)
    loc_max = maximum_filter(np.where(valid, d, 0.0), size=7)
    loc_min = np.where(np.isfinite(loc_min), loc_min, float(np.min(d[valid])))
    refined = np.clip(refined, loc_min, np.maximum(loc_max, loc_min))
    # Keep discrete surfaces discrete when RGB provides no matching edge.
    # A guided filter otherwise replaces the gap with artificial occluders.
    discontinuity = np.zeros_like(valid)
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        step = np.abs(d[first] - d[second]) > 0.15 * np.minimum(d[first], d[second])
        step &= valid[first] & valid[second]
        discontinuity[first] |= step
        discontinuity[second] |= step
    near_invalid = minimum_filter(valid, size=7) == 0
    refined = np.where(discontinuity | near_invalid, d, refined)
    return np.where(valid, refined, 0.0).astype(np.float32)


def clean_depth_background_skirt(
    depth: np.ndarray,
    rgb_srgb: np.ndarray,
    semantic_masks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Snap monocular depth skirts on smooth background pixels back to the background manifold.

    Monocular depth models often bleed foreground depth onto adjacent or enclosed smooth
    background pixels (e.g., hair gaps, finger spaces, sculptural cutouts). This detects
    low-gradient background pixels outside foreground masks whose depth was pulled below
    the background manifold and restores them toward the local background depth.
    """
    from scipy.ndimage import gaussian_filter, maximum_filter, sobel
    import cv2

    d = np.asarray(depth, dtype=np.float32)
    valid = d > 0
    if not np.any(valid):
        return d

    z_fg_p15, z_bg_med = np.percentile(d[valid], [15.0, 82.0])
    if z_bg_med <= 1.25 * max(float(z_fg_p15), 1e-4):
        return d

    rgb = np.asarray(rgb_srgb, dtype=np.float32)
    y = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    gx = sobel(y, axis=1) / 8.0
    gy = sobel(y, axis=0) / 8.0
    edge_mag = np.hypot(gx, gy)

    bg_seed = valid & (d >= 0.80 * z_bg_med)
    if not np.any(bg_seed):
        return d

    bg_y_med = float(np.median(y[bg_seed]))
    bg_y_std = float(np.std(y[bg_seed]))
    # Only clean background depth skirts on genuinely dark, smooth studio/cutout backdrops.
    # Medium-bright or textured room/desk backdrops (e.g. out-of-focus hands/tables) should not
    # match shaded foreground skin or objects.
    if bg_y_med >= 0.14 or bg_y_std >= 0.09:
        return d

    y_tol = min(max(bg_y_std * 1.4, 0.03), 0.065)
    looks_like_bg = (np.abs(y - bg_y_med) <= y_tol) & (y < 0.14) & (edge_mag < 0.045)
    if semantic_masks:
        fg_union = np.zeros(d.shape, dtype=np.float32)
        for mv in semantic_masks.values():
            fg_union = np.maximum(fg_union, np.clip(np.asarray(mv, dtype=np.float32), 0.0, 1.0))
        if float(np.mean(fg_union > 0.2)) >= 0.015:
            looks_like_bg = looks_like_bg & (fg_union < 0.12)

    # Require pixels to be connected to a far background seed or form a tiny dark enclosed cutout.
    cand_u8 = (valid & looks_like_bg).astype(np.uint8)
    n_lbl, labels = cv2.connectedComponents(cand_u8, connectivity=8)
    if n_lbl <= 1:
        return d
    keep_mask = np.zeros(d.shape, dtype=bool)
    max_hole_area = max(16, int(0.015 * d.size))
    for lbl in range(1, n_lbl):
        comp = labels == lbl
        if np.any(comp & bg_seed) or (int(np.sum(comp)) <= max_hole_area and float(np.median(y[comp])) < 0.08):
            keep_mask |= comp

    pulled_near = valid & (d < 0.75 * z_bg_med) & keep_mask
    if not np.any(pulled_near):
        return d

    # Estimate local background depth from nearby confident background seeds.
    h, w = d.shape
    k = max(15, (min(h, w) // 10) | 1)
    k = min(k, 65)
    local_bg_depth = maximum_filter(np.where(bg_seed, d, 0.0), size=k)
    local_bg_depth = np.where(local_bg_depth >= 0.78 * z_bg_med, local_bg_depth, float(z_bg_med))

    # Smooth transition weight so crisp foreground edges don't get eroded.
    skirt_w = gaussian_filter(pulled_near.astype(np.float32), sigma=1.0, mode="reflect")
    skirt_w = np.where(pulled_near, np.clip(skirt_w * 1.35, 0.0, 1.0), 0.0).astype(np.float32)
    cleaned = d * (1.0 - skirt_w) + local_bg_depth * skirt_w
    return np.where(valid, cleaned, 0.0).astype(np.float32)


def integrate_normals_with_depth_prior(
    depth: np.ndarray,
    normals: np.ndarray,
    camera: CameraModel,
    *,
    screen_lambda: float = 0.06,
    edge_threshold: float = 0.12,
    normal_confidence: np.ndarray | None = None,
) -> np.ndarray:
    """Confidence-weighted perspective integration in log-depth.

    Solve ||sqrt(W)(D log Z - g(N, camera))||^2 + lambda ||log Z - log Z0||^2.
    The same edge weights enter both sides of the solve; invalid pixels and
    depth discontinuities are disconnected, rather than blurred by a global DCT.
    """
    from scipy.sparse.linalg import LinearOperator, cg

    camera.validate()
    z0 = np.asarray(depth, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    if z0.ndim != 2 or min(z0.shape, default=0) < 2 or not np.isfinite(z0).all() or np.any(z0 < 0):
        raise ValueError("depth must be finite non-negative camera-Z, at least 2x2.")
    if n.shape != (*z0.shape, 3) or not np.isfinite(n).all():
        raise ValueError("normals must be finite and aligned with depth (HxWx3).")
    if not np.isfinite([screen_lambda, edge_threshold]).all() or screen_lambda <= 0 or edge_threshold <= 0:
        raise ValueError("screen_lambda and edge_threshold must be finite and positive.")
    conf = np.ones_like(z0) if normal_confidence is None else np.asarray(normal_confidence, dtype=np.float64)
    if conf.shape != z0.shape or not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 1)):
        raise ValueError("normal_confidence must match depth and be finite in [0,1].")

    key = (_geom_digest(depth), _geom_digest(normals), _geom_digest(normal_confidence),
           camera.fx, camera.fy, camera.cx, camera.cy, screen_lambda, edge_threshold)
    with _GEOMETRY_CACHE_LOCK:
        cached = _DEPTH_FUSION_CACHE.get(key)
        if cached is not None:
            _DEPTH_FUSION_CACHE.move_to_end(key)
            return cached.copy()

    valid = z0 > 0
    log_z = np.log(np.where(valid, z0, 1.0))
    lengths = np.linalg.norm(n, axis=-1)
    n = n / np.maximum(lengths[..., None], 1e-8)
    support = valid & (lengths > 1e-6)
    yy, xx = np.indices(z0.shape, dtype=np.float64)
    rays = np.stack(((xx - camera.cx) / camera.fx, (camera.cy - yy) / camera.fy, np.ones_like(z0)), axis=-1)

    def edge_terms(first, second):
        edge_n = n[first] + n[second]
        edge_n /= np.maximum(np.linalg.norm(edge_n, axis=-1, keepdims=True), 1e-8)
        d1 = np.sum(edge_n * rays[first], axis=-1)
        d2 = np.sum(edge_n * rays[second], axis=-1)
        prior_gradient = log_z[second] - log_z[first]
        usable = (support[first] & support[second] & (d1 * d2 > 0)
                  & (np.abs(d1) > 1e-4) & (np.abs(d2) > 1e-4)
                  & (np.abs(prior_gradient) < edge_threshold))
        weights = (usable * np.minimum(conf[first], conf[second])
                   * np.exp(-(prior_gradient / edge_threshold) ** 2))
        # On a plane n.P = c and P = Z*ray, Z2/Z1 = (n.ray1)/(n.ray2).
        target = np.log(np.maximum(np.abs(d1), 1e-8)) - np.log(np.maximum(np.abs(d2), 1e-8))
        return weights, target - prior_gradient

    wx, gx = edge_terms((slice(None), slice(None, -1)), (slice(None), slice(1, None)))
    wy, gy = edge_terms((slice(None, -1), slice(None)), (slice(1, None), slice(None)))

    def adjoint(x, y):
        out = np.zeros_like(z0)
        out[:, :-1] -= x
        out[:, 1:] += x
        out[:-1, :] -= y
        out[1:, :] += y
        return out

    def matvec(vector):
        x = vector.reshape(z0.shape)
        return (screen_lambda * x + adjoint(wx * np.diff(x, axis=1), wy * np.diff(x, axis=0))).ravel()

    diagonal = np.full_like(z0, screen_lambda)
    diagonal[:, :-1] += wx
    diagonal[:, 1:] += wx
    diagonal[:-1, :] += wy
    diagonal[1:, :] += wy
    operator = LinearOperator((z0.size, z0.size), matvec=matvec, dtype=np.float64)
    preconditioner = LinearOperator(operator.shape, matvec=lambda x: x / diagonal.ravel(), dtype=np.float64)
    delta, status = cg(operator, adjoint(wx * gx, wy * gy).ravel(), M=preconditioner, atol=1e-9, maxiter=400)
    if status != 0:
        raise RuntimeError(f"Normal-depth integration failed to converge (solver status {status}).")
    z_out = np.where(valid, np.exp(log_z + delta.reshape(z0.shape)), 0.0).astype(np.float32)
    if not np.isfinite(z_out).all():
        raise RuntimeError("Normal-depth integration produced non-finite depth.")
    with _GEOMETRY_CACHE_LOCK:
        _DEPTH_FUSION_CACHE[key] = z_out.copy()
        _DEPTH_FUSION_CACHE.move_to_end(key)
        while len(_DEPTH_FUSION_CACHE) > _GEOMETRY_CACHE_MAX:
            _DEPTH_FUSION_CACHE.popitem(last=False)
    return z_out


def _compute_albedo_edge_mask(src_rgb: np.ndarray) -> np.ndarray:
    """Detect high-contrast albedo/chromatic boundaries where normal bump must be suppressed."""
    from scipy.ndimage import gaussian_filter

    arr = np.asarray(src_rgb, dtype=np.float32)
    gx = np.zeros(arr.shape[:2], dtype=np.float32)
    gy = np.zeros(arr.shape[:2], dtype=np.float32)
    dx = arr[:, 2:, :] - arr[:, :-2, :]
    dy = arr[2:, :, :] - arr[:-2, :, :]
    gx[:, 1:-1] = 0.5 * np.sqrt(np.sum(dx * dx, axis=-1))
    gy[1:-1, :] = 0.5 * np.sqrt(np.sum(dy * dy, axis=-1))
    g_mag = np.sqrt(gx * gx + gy * gy)
    g_smooth = gaussian_filter(g_mag, sigma=1.1, mode="reflect")
    return np.clip((g_smooth - 0.035) / 0.09, 0.0, 1.0).astype(np.float32)


def _compute_halftone_periodicity_mask(luma: np.ndarray) -> np.ndarray:
    """Detect regular periodic halftone dots/hatching via local 2D FFT spectral peakiness."""
    import cv2
    from scipy.ndimage import gaussian_filter

    h, w = luma.shape
    hp = (luma - gaussian_filter(luma, sigma=2.5, mode="reflect")).astype(np.float32)
    tile = 32
    if h < tile or w < tile:
        return np.zeros((h, w), dtype=np.float32)

    ny = max(1, h // tile)
    nx = max(1, w // tile)
    win = np.outer(np.hanning(tile), np.hanning(tile)).astype(np.float32)
    fy = np.fft.fftfreq(tile)
    fx = np.fft.fftfreq(tile)
    fr2 = fy[:, None] ** 2 + fx[None, :] ** 2
    # Periodic frequencies with period roughly 2.2 px to 12 px.
    band_mask = (fr2 >= (1.0 / 12.0) ** 2) & (fr2 <= (1.0 / 2.2) ** 2)

    grid = np.zeros((ny, nx), dtype=np.float32)
    ys = np.linspace(0, h - tile, ny, dtype=int) if ny > 1 else np.array([0])
    xs = np.linspace(0, w - tile, nx, dtype=int) if nx > 1 else np.array([0])
    for iy, y0 in enumerate(ys):
        for ix, x0 in enumerate(xs):
            patch = hp[y0:y0 + tile, x0:x0 + tile]
            band_rms = float(np.sqrt(np.mean(patch * patch)))
            if band_rms < 0.015:
                continue
            spec = np.abs(np.fft.fft2(patch * win)) ** 2
            vals = spec[band_mask]
            mean_v = float(np.mean(vals))
            if mean_v <= 1e-10:
                continue
            peak_ratio = float(np.max(vals)) / mean_v
            score = np.clip((peak_ratio - 18.0) / 30.0, 0.0, 1.0) * np.clip((band_rms - 0.015) / 0.03, 0.0, 1.0)
            grid[iy, ix] = float(score)

    if ny == 1 and nx == 1:
        return np.full((h, w), grid[0, 0], dtype=np.float32)
    return np.clip(cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)


def extract_micro_normal_bump(
    normals: np.ndarray,
    rgb_srgb: np.ndarray,
    *,
    strength: float = 0.05,
    roughness: np.ndarray | None = None,
    albedo: np.ndarray | None = None,
    edge_halftone_suppress: bool = False,
) -> np.ndarray:
    """Subtly perturb macro surface normals with band-limited RGB micro-relief without over-sharpening pores/grain."""
    if strength <= 0.0:
        return normals
    from scipy.ndimage import gaussian_filter

    n = np.asarray(normals, dtype=np.float32)
    rgb = np.asarray(rgb_srgb, dtype=np.float32)
    y = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    # Band-limit micro-relief (sigma 1.6 - 4.0) so 1px JPEG/skin noise never becomes crispy AI-upscaled emboss.
    hp = gaussian_filter(y, sigma=1.4, mode="reflect") - gaussian_filter(y, sigma=3.5, mode="reflect")

    gx = np.zeros_like(hp)
    gx[:, 1:-1] = 0.5 * (hp[:, 2:] - hp[:, :-2])
    gy = np.zeros_like(hp)
    gy[1:-1, :] = 0.5 * (hp[2:, :] - hp[:-2, :])

    gx = 0.04 * np.tanh(gx / 0.04)
    gy = 0.04 * np.tanh(gy / 0.04)

    bump_w = np.full(y.shape, float(strength) * 1.6, dtype=np.float32)
    if roughness is not None:
        r = np.clip(np.asarray(roughness, dtype=np.float32), 0.0, 1.0)
        bump_w = bump_w * np.clip((r - 0.12) / 0.25, 0.10, 1.0)
    if edge_halftone_suppress:
        edge_src = albedo if albedo is not None else rgb
        albedo_edge_mask = _compute_albedo_edge_mask(edge_src)
        halftone_periodicity_mask = _compute_halftone_periodicity_mask(y)
        bump_w = bump_w * (1.0 - albedo_edge_mask) * (1.0 - halftone_periodicity_mask)

    pert = np.stack([-gx * bump_w, gy * bump_w, np.zeros_like(gx)], axis=-1)
    n_out = n + pert
    n_out = n_out / np.maximum(np.linalg.norm(n_out, axis=-1, keepdims=True), 1e-8)
    return n_out.astype(np.float32)


def compute_depth_normal_consistency(
    points: np.ndarray,
    depth: np.ndarray,
    normals: np.ndarray,
) -> dict[str, object]:
    """Compare supplied surface normals against edge-aware depth-derived normals."""
    valid = depth > 0
    n_depth, depth_rel = estimate_normals(points, depth, np.ones_like(depth, dtype=np.float32))
    n_sup = np.asarray(normals, dtype=np.float32)
    n_sup = n_sup / np.maximum(np.linalg.norm(n_sup, axis=-1, keepdims=True), 1e-8)
    cos_sim = np.clip(np.sum(n_sup * n_depth, axis=-1), -1.0, 1.0).astype(np.float32)
    support = valid & (depth_rel > 0.25)
    if not np.any(support):
        support = valid
    angles = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0))).astype(np.float32)
    disagreement = np.clip(0.5 * (1.0 - cos_sim), 0.0, 1.0).astype(np.float32)
    return {
        "cos_similarity": cos_sim,
        "depth_support": depth_rel,
        "disagreement": disagreement,
        "mean_angle_deg": float(np.mean(angles[support])) if np.any(support) else 0.0,
        "p95_angle_deg": float(np.percentile(angles[support], 95)) if np.any(support) else 0.0,
        "disagreement_fraction": float(np.mean(angles[support] > 35.0)) if np.any(support) else 0.0,
    }


def prepare_geometry(
    scene: SceneBuffers,
    camera: CameraModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare points, normalized normals and a [0,1] geometry-reliability map (content-keyed LRU cached)."""
    key = (
        _geom_digest(scene.depth),
        _geom_digest(scene.depth_confidence),
        _geom_digest(scene.normals),
        _geom_digest(scene.geometry_confidence),
        float(camera.fx),
        float(camera.fy),
        float(camera.cx),
        float(camera.cy),
    )
    with _GEOMETRY_CACHE_LOCK:
        cached = _GEOMETRY_CACHE.get(key)
        if cached is not None:
            _GEOMETRY_CACHE.move_to_end(key)
            return cached

    points = backproject_depth(scene.depth, camera)
    valid_depth = scene.depth > 0

    if scene.normals is not None:
        normals = np.array(scene.normals, dtype=np.float32, copy=True)
        lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
        normals /= np.maximum(lengths, 1e-8)
        normals[~valid_depth] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        if scene.geometry_confidence is not None:
            prior = np.minimum(scene.geometry_confidence, scene.depth_confidence)
        else:
            prior = scene.depth_confidence
        consistency = compute_depth_normal_consistency(points, scene.depth, normals)
        cons_w = 1.0 - 0.85 * np.asarray(consistency["disagreement"])
        # Agreement alone doesn't validate a pixel on a discontinuity: both
        # normal estimates can agree with the same one-sided surface tangent.
        support = np.minimum(prior, consistency["depth_support"]) if scene.geometry_confidence is None else prior
        geometry_confidence = (support * cons_w).astype(np.float32)
        geometry_confidence[lengths[..., 0] < 1e-6] = 0.0
    else:
        normals, geometry_confidence = estimate_normals(
            points, scene.depth, scene.depth_confidence
        )

    geometry_confidence = np.clip(geometry_confidence, 0.0, 1.0)
    geometry_confidence[~valid_depth] = 0.0
    normals_out = normals.astype(np.float32)
    conf_out = geometry_confidence.astype(np.float32)
    points.setflags(write=False)
    normals_out.setflags(write=False)
    conf_out.setflags(write=False)
    with _GEOMETRY_CACHE_LOCK:
        _GEOMETRY_CACHE[key] = (points, normals_out, conf_out)
        _GEOMETRY_CACHE.move_to_end(key)
        while len(_GEOMETRY_CACHE) > _GEOMETRY_CACHE_MAX:
            _GEOMETRY_CACHE.popitem(last=False)
    return points, normals_out, conf_out


def estimate_subject_bounding_sphere(
    scene: SceneBuffers,
    points: np.ndarray | None = None,
    camera: CameraModel | None = None,
) -> tuple[np.ndarray, float, bool, np.ndarray]:
    """Estimate fixed subject/foreground bounding sphere (center_xyz, R_subject, is_landscape, fg_pts).

    Independent of light placement so relative falloff and light placement share a fixed scene scale.
    """
    from .scene_policy import classify_scene_scale

    if points is None:
        if camera is None:
            raise ValueError("estimate_subject_bounding_sphere requires points or camera.")
        points = backproject_depth(scene.depth, camera)

    valid = (scene.depth > 0) & np.isfinite(scene.depth)
    if not np.any(valid):
        return np.array([0.0, 0.0, 2.0], dtype=np.float64), 0.75, False, np.empty((0, 3), dtype=np.float32)

    scale_info = classify_scene_scale(scene)
    subj = scale_info["subject_mask"]
    env_surf = scale_info["env_surface_mask"]
    is_landscape = bool(scale_info["is_landscape"])

    if is_landscape:
        fg = valid & (scale_info["macro_anchor_mask"] > 0.25)
    else:
        fg = valid & (subj > 0.35)
        if not np.any(fg):
            fg = valid & (env_surf > 0.1)
    if not np.any(fg):
        fg = valid

    fg_pts = points[fg]
    center = np.median(fg_pts, axis=0).astype(np.float64)
    p15 = np.percentile(fg_pts, 15, axis=0)
    p85 = np.percentile(fg_pts, 85, axis=0)
    half_diag = 0.5 * float(np.linalg.norm(p85 - p15))
    radial_p90 = float(np.percentile(np.linalg.norm(fg_pts.astype(np.float64) - center[None, :], axis=1), 90))
    r_subject = max(half_diag, radial_p90, 0.25)
    return center, float(r_subject), is_landscape, fg_pts


def _enforce_camera_axis_offset(
    dir_to_light: np.ndarray,
    min_axis_offset_deg: float,
) -> np.ndarray:
    """Push light direction away from the camera axis (-Z) by at least min_axis_offset_deg."""
    min_deg = float(max(min_axis_offset_deg, 0.0))
    if min_deg <= 0.0:
        return dir_to_light
    v = np.asarray(dir_to_light, dtype=np.float64)
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    # Camera axis points toward camera: (0, 0, -1).
    cos_axis = float(np.clip(-v[2], -1.0, 1.0))
    ang = float(np.arccos(cos_axis))
    min_rad = float(np.radians(min_deg))
    if ang >= min_rad:
        return v
    xy = v[:2].copy()
    xy_norm = float(np.linalg.norm(xy))
    if xy_norm < 1e-6:
        # Default upper-left off-axis direction when placed dead-on camera axis.
        xy = np.array([-0.85, 0.52678], dtype=np.float64)
        xy_norm = float(np.linalg.norm(xy))
    xy_hat = xy / xy_norm
    z_sign = -1.0 if v[2] <= 0.0 else 1.0
    out = np.array([
        xy_hat[0] * np.sin(min_rad),
        xy_hat[1] * np.sin(min_rad),
        z_sign * np.cos(min_rad),
    ], dtype=np.float64)
    return out / max(float(np.linalg.norm(out)), 1e-8)


def place_point_light_at_uv(
    scene: SceneBuffers,
    camera: CameraModel,
    u: float,
    v: float,
    *,
    standoff_fraction: float = 0.25,
    min_z: float = 0.45,
    distance_scale: float = 1.6,
    use_bounding_sphere: bool = False,
    min_axis_offset_deg: float | None = None,
) -> tuple[float, float, float]:
    """Place a 3D point light in camera space aligned with normalized image coordinates (u, v).

    When `use_bounding_sphere=True`, places the light in the subject's bounding sphere
    `(C, R_subject)` using `(azimuth, elevation, r / R_subject = distance_scale)` with a
    minimum angular offset from the camera axis.
    """
    u_c = float(np.clip(u, 0.0, 1.0))
    v_c = float(np.clip(v, 0.0, 1.0))
    h, w = scene.shape
    depth = np.asarray(scene.depth, dtype=np.float32)
    valid = (depth > 0) & np.isfinite(depth)
    if not np.any(valid):
        return (0.0, 0.0, 1.0)

    if use_bounding_sphere:
        center, r_subject, is_landscape, fg_pts = estimate_subject_bounding_sphere(scene, camera=camera)
        px = u_c * float(max(w - 1, 1))
        py = v_c * float(max(h - 1, 1))
        # Project subject center to pixel coordinates so (u, v) orbits the subject itself.
        c_z = max(float(center[2]), 1e-3)
        c_px = float(camera.cx) + float(camera.fx) * float(center[0]) / c_z
        c_py = float(camera.cy) - float(camera.fy) * float(center[1]) / c_z
        du = float(np.clip((px - c_px) / max(0.5 * float(w), 1.0), -1.35, 1.35))
        dv = float(np.clip((c_py - py) / max(0.5 * float(h), 1.0), -1.20, 1.20))
        az = du * (0.48 * np.pi)
        el = dv * (0.38 * np.pi)
        dir_to_light = np.array([
            np.sin(az) * np.cos(el),
            np.sin(el),
            -np.cos(az) * np.cos(el),
        ], dtype=np.float64)
        eff_min_deg = 18.0 if min_axis_offset_deg is None else float(min_axis_offset_deg)
        dir_to_light = _enforce_camera_axis_offset(dir_to_light, eff_min_deg)
        radius = (
            max(3.0 * r_subject, 6.0) * float(max(distance_scale, 0.35))
            if is_landscape
            else r_subject * float(max(distance_scale, 0.35))
        )
        pos = center + dir_to_light * radius
        if pos[2] < float(min_z):
            t = (float(min_z) - float(center[2])) / min(float(dir_to_light[2]), -1e-4)
            pos = center + dir_to_light * max(t, 0.25 * r_subject)
            pos[2] = float(min_z)
        return (round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4))

    # Determine foreground-safe depth envelope excluding sky/horizon masks if present.
    from .scene_policy import detect_sky_horizon_mask
    sky_mask = detect_sky_horizon_mask(scene)
    fg_cand = valid & (scene.lightable_mask > 0.05) & (sky_mask < 0.25)
    fg_depths = depth[fg_cand] if np.any(fg_cand) else depth[valid]
    z_fg_ref = float(np.percentile(fg_depths, 10))

    px = int(np.clip(round(u_c * (w - 1)), 0, w - 1))
    py = int(np.clip(round(v_c * (h - 1)), 0, h - 1))
    y0, y1 = max(0, py - 6), min(h, py + 7)
    x0, x1 = max(0, px - 6), min(w, px + 7)
    patch_d = depth[y0:y1, x0:x1]
    patch_valid = patch_d[patch_d > 0]
    z_local = float(np.median(patch_valid)) if patch_valid.size else z_fg_ref

    # Clamp local depth to stay in front of foreground subjects (never place bulb behind a person/face).
    z_anchor = min(z_local, z_fg_ref * 1.10)
    z_med = float(np.median(depth[valid]))
    pull = float(np.clip(float(standoff_fraction) * z_med, 0.35, 1.15))
    z_light = max(z_anchor - pull, float(min_z))

    # Project along exact camera ray for pixel (px, py) at depth z_light.
    lx = (float(px) - float(camera.cx)) / max(float(camera.fx), 1e-6) * z_light
    ly = (float(camera.cy) - float(py)) / max(float(camera.fy), 1e-6) * z_light
    return (round(lx, 4), round(ly, 4), round(z_light, 4))


def place_studio_light(
    scene: SceneBuffers,
    camera: CameraModel,
    *,
    azimuth_deg: float = -48.0,
    elevation_deg: float = 24.0,
    distance_scale: float = 1.35,
    min_z: float = 0.45,
    use_bounding_sphere: bool = False,
    min_axis_offset_deg: float | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Place an off-axis 3D studio or sky-scale light orbiting the relevant scene mass.

    When `use_bounding_sphere=True`, places the light in the subject's bounding sphere
    `(C, R_subject)` using `(azimuth_deg, elevation_deg, r / R_subject = distance_scale)`
    with a minimum angular offset from the camera axis.

    Returns `(position_xyz, aim_direction_xyz)` in camera coordinates (+X right, +Y up, +Z into scene).
    """
    valid = (scene.depth > 0) & np.isfinite(scene.depth)
    if not np.any(valid):
        return ((-1.2, 0.8, 1.0), (0.6, -0.35, 0.71))

    center, r_subject, is_landscape, fg_pts = estimate_subject_bounding_sphere(scene, camera=camera)
    if use_bounding_sphere:
        eff_el = max(float(elevation_deg), 26.0) if is_landscape else float(elevation_deg)
        radius = (
            max(3.0 * r_subject, 6.0) * float(max(distance_scale, 0.35))
            if is_landscape
            else r_subject * float(max(distance_scale, 0.35))
        )
        az = np.radians(float(azimuth_deg))
        el = np.radians(eff_el)
        dir_to_light = np.array([
            np.sin(az) * np.cos(el),
            np.sin(el),
            -np.cos(az) * np.cos(el),
        ], dtype=np.float64)
        eff_min_deg = 18.0 if min_axis_offset_deg is None else float(min_axis_offset_deg)
        dir_to_light = _enforce_camera_axis_offset(dir_to_light, eff_min_deg)
        pos = center + dir_to_light * radius
        if is_landscape:
            ridge_top_y = float(np.percentile(fg_pts[:, 1], 95))
            min_sky_y = ridge_top_y + 0.70 * max(r_subject, 0.5)
            if pos[1] < min_sky_y:
                pos[1] = min_sky_y
        if pos[2] < float(min_z):
            pos[2] = float(min_z)
        aim = center - pos
        aim = aim / max(float(np.linalg.norm(aim)), 1e-8)
        pos_t = (round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4))
        aim_t = (round(float(aim[0]), 4), round(float(aim[1]), 4), round(float(aim[2]), 4))
        return pos_t, aim_t

    p15 = np.percentile(fg_pts, 15, axis=0)
    p85 = np.percentile(fg_pts, 85, axis=0)
    span = float(np.linalg.norm(p85 - p15))
    if is_landscape:
        # Place landscape lights at sky/sun standoff well above visible mountain ridges.
        radius = max(1.65 * span, 6.0) * float(max(distance_scale, 0.35))
        eff_el = max(float(elevation_deg), 26.0)
    else:
        radius = float(np.clip(0.55 * span, 0.75, 3.2)) * float(max(distance_scale, 0.35))
        eff_el = float(elevation_deg)

    az = np.radians(float(azimuth_deg))
    el = np.radians(eff_el)
    dir_to_light = np.array([
        np.sin(az) * np.cos(el),
        np.sin(el),
        -np.cos(az) * np.cos(el),
    ], dtype=np.float64)
    pos = center + dir_to_light * radius
    if is_landscape:
        ridge_top_y = float(np.percentile(fg_pts[:, 1], 95))
        min_sky_y = ridge_top_y + 0.35 * max(span, 1.0)
        if pos[1] < min_sky_y:
            pos[1] = min_sky_y
    if pos[2] < float(min_z):
        t = (float(min_z) - float(center[2])) / min(float(dir_to_light[2]), -1e-4)
        pos = center + dir_to_light * max(t, 0.25)
        pos[2] = float(min_z)

    aim = center - pos
    aim = aim / max(float(np.linalg.norm(aim)), 1e-8)
    pos_t = (round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4))
    aim_t = (round(float(aim[0]), 4), round(float(aim[1]), 4), round(float(aim[2]), 4))
    return pos_t, aim_t


def compute_screen_space_ao(
    points: np.ndarray,
    normals: np.ndarray,
    depth: np.ndarray,
    *,
    radii: tuple[int, ...] = (3, 9, 20),
) -> np.ndarray:
    """Compute cached multi-scale depth-horizon ambient occlusion in [0.35, 1.0] for crease/contact grounding."""
    import cv2
    from scipy.ndimage import gaussian_filter

    h, w = depth.shape
    key = (_geom_digest(depth), _geom_digest(normals), tuple(radii), h, w)
    with _GEOMETRY_CACHE_LOCK:
        hit = _AO_CACHE.get(key)
        if hit is not None:
            _AO_CACHE.move_to_end(key)
            return hit

    scale = min(1.0, 384.0 / float(max(h, w)))
    if scale < 0.99:
        hw = max(16, int(round(h * scale)))
        ww = max(16, int(round(w * scale)))
        pts_w = cv2.resize(points, (ww, hw), interpolation=cv2.INTER_AREA)
        nrm_w = cv2.resize(normals, (ww, hw), interpolation=cv2.INTER_AREA)
        nrm_w = nrm_w / np.maximum(np.linalg.norm(nrm_w, axis=-1, keepdims=True), 1e-8)
        dep_w = cv2.resize(depth, (ww, hw), interpolation=cv2.INTER_AREA)
        eff_radii = tuple(max(1, int(round(r * scale))) for r in radii)
    else:
        hw, ww = h, w
        pts_w, nrm_w, dep_w = points, normals, depth
        eff_radii = radii

    valid = dep_w > 0
    if not np.any(valid):
        out = np.ones((h, w), dtype=np.float32)
        out.setflags(write=False)
        return out

    z_med = max(float(np.median(dep_w[valid])), 1e-3)
    max_r = max(0.35 * z_med, 0.40)
    occ_sum = np.zeros((hw, ww), dtype=np.float32)
    count = 0

    for rad in eff_radii:
        diag = max(1, int(round(rad * 0.7071)))
        offsets = (
            (0, rad), (0, -rad), (rad, 0), (-rad, 0),
            (diag, diag), (diag, -diag), (-diag, diag), (-diag, -diag),
        )
        for dy, dx in offsets:
            pts_n = np.roll(np.roll(pts_w, dy, axis=0), dx, axis=1)
            val_n = np.roll(np.roll(valid, dy, axis=0), dx, axis=1).copy()
            if dy > 0:
                val_n[:dy, :] = False
            elif dy < 0:
                val_n[dy:, :] = False
            if dx > 0:
                val_n[:, :dx] = False
            elif dx < 0:
                val_n[:, dx:] = False
            delta = pts_n - pts_w
            dist = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1), 1e-8))
            sin_elev = np.sum(nrm_w * (delta / dist[..., None]), axis=-1)
            range_w = np.clip(1.0 - dist / max_r, 0.0, 1.0)
            hit = np.where(valid & val_n & (sin_elev > 0.12), np.clip((sin_elev - 0.12) * 1.15, 0.0, 1.0) * range_w, 0.0)
            occ_sum += hit.astype(np.float32)
            count += 1

    ao_raw = 1.0 - np.clip(occ_sum / max(float(count) * 0.25, 1.0), 0.0, 0.65)
    ao_lo = np.clip(gaussian_filter(ao_raw, 1.2, mode="reflect"), 0.35, 1.0).astype(np.float32)
    out = cv2.resize(ao_lo, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) if scale < 0.99 else ao_lo
    out.setflags(write=False)
    with _GEOMETRY_CACHE_LOCK:
        _AO_CACHE[key] = out
        _AO_CACHE.move_to_end(key)
        while len(_AO_CACHE) > _GEOMETRY_CACHE_MAX:
            _AO_CACHE.popitem(last=False)
    return out


def compute_gtao(
    points: np.ndarray,
    normals: np.ndarray,
    depth: np.ndarray,
    *,
    radii: tuple[int, ...] = (2, 5, 10, 18),
) -> np.ndarray:
    """Compute Ground-Truth Ambient Occlusion (GTAO, Jimenez 2016) over horizon slices."""
    import cv2
    from scipy.ndimage import gaussian_filter

    h, w = depth.shape
    key = ("gtao", _geom_digest(depth), _geom_digest(normals), tuple(radii), h, w)
    with _GEOMETRY_CACHE_LOCK:
        hit = _AO_CACHE.get(key)
        if hit is not None:
            _AO_CACHE.move_to_end(key)
            return hit

    scale = min(1.0, 384.0 / float(max(h, w)))
    if scale < 0.99:
        hw = max(16, int(round(h * scale)))
        ww = max(16, int(round(w * scale)))
        pts_w = cv2.resize(points, (ww, hw), interpolation=cv2.INTER_AREA).astype(np.float32)
        nrm_w = cv2.resize(normals, (ww, hw), interpolation=cv2.INTER_AREA).astype(np.float32)
        nrm_w = nrm_w / np.maximum(np.linalg.norm(nrm_w, axis=-1, keepdims=True), 1e-8)
        dep_w = cv2.resize(depth, (ww, hw), interpolation=cv2.INTER_AREA).astype(np.float32)
        eff_radii = tuple(max(1, int(round(r * scale))) for r in radii)
    else:
        hw, ww = h, w
        pts_w = np.asarray(points, dtype=np.float32)
        nrm_w = np.asarray(normals, dtype=np.float32)
        dep_w = np.asarray(depth, dtype=np.float32)
        eff_radii = radii

    valid = dep_w > 0
    if not np.any(valid):
        out = np.ones((h, w), dtype=np.float32)
        out.setflags(write=False)
        return out

    z_med = max(float(np.median(dep_w[valid])), 1e-3)
    max_r = max(0.35 * z_med, 0.40)
    view = -pts_w / np.maximum(np.linalg.norm(pts_w, axis=-1, keepdims=True), 1e-8)

    # Four screen-space azimuthal slice axes covering 8 opposing horizon directions.
    slice_axes = ((0.0, 1.0), (1.0, 0.0), (0.70710677, 0.70710677), (0.70710677, -0.70710677))
    ao_acc = np.zeros((hw, ww), dtype=np.float32)
    half_pi = np.float32(0.5 * np.pi)

    for sy_f, sx_f in slice_axes:
        # Image +dx -> +X, +dy -> -Y in camera coords.
        t_raw = np.broadcast_to(np.array([sx_f, -sy_f, 0.0], dtype=np.float32), (hw, ww, 3))
        t_dir = t_raw - np.sum(t_raw * view, axis=-1, keepdims=True) * view
        t_dir = t_dir / np.maximum(np.linalg.norm(t_dir, axis=-1, keepdims=True), 1e-8)
        ortho = np.cross(view, t_dir)
        ortho = ortho / np.maximum(np.linalg.norm(ortho, axis=-1, keepdims=True), 1e-8)

        n_proj = nrm_w - np.sum(nrm_w * ortho, axis=-1, keepdims=True) * ortho
        n_proj_len = np.linalg.norm(n_proj, axis=-1).astype(np.float32)
        n_hat = n_proj / np.maximum(n_proj_len[..., None], 1e-8)
        gamma = np.arctan2(
            np.sum(n_hat * t_dir, axis=-1),
            np.sum(n_hat * view, axis=-1),
        ).astype(np.float32)

        h1_max = np.clip(half_pi + gamma, 0.0, np.pi).astype(np.float32)
        h2_max = np.clip(half_pi - gamma, 0.0, np.pi).astype(np.float32)
        h1 = h1_max.copy()
        h2 = h2_max.copy()

        for rad in eff_radii:
            dy_s = int(round(sy_f * rad))
            dx_s = int(round(sx_f * rad))
            if dy_s == 0 and dx_s == 0:
                continue
            for sign, h_cur, h_lim in ((1, h1, h1_max), (-1, h2, h2_max)):
                # np.roll(arr, -k) reads arr[i + k], so negative roll steps along +t_dir.
                ry = -sign * dy_s
                rx = -sign * dx_s
                pts_n = np.roll(np.roll(pts_w, ry, axis=0), rx, axis=1)
                val_n = np.roll(np.roll(valid, ry, axis=0), rx, axis=1).copy()
                if ry > 0:
                    val_n[:ry, :] = False
                elif ry < 0:
                    val_n[ry:, :] = False
                if rx > 0:
                    val_n[:, :rx] = False
                elif rx < 0:
                    val_n[:, rx:] = False
                delta = pts_n - pts_w
                dist = np.sqrt(np.maximum(np.sum(delta * delta, axis=-1), 1e-8))
                d_hat = delta / dist[..., None]
                cos_h = np.clip(np.sum(d_hat * view, axis=-1), -1.0, 1.0)
                h_sample = np.arccos(cos_h).astype(np.float32)
                falloff_w = np.clip(1.0 - (dist / max_r) ** 2, 0.0, 1.0).astype(np.float32)
                h_eff = np.where(
                    valid & val_n & (dist < max_r),
                    h_lim + falloff_w * (np.minimum(h_sample, h_lim) - h_lim),
                    h_lim,
                )
                if sign > 0:
                    h1 = np.minimum(h1, h_eff)
                else:
                    h2 = np.minimum(h2, h_eff)

        a1 = 0.25 * (-np.cos(2.0 * h1 - gamma) + np.cos(gamma) + 2.0 * h1 * np.sin(gamma))
        a2 = 0.25 * (-np.cos(2.0 * h2 + gamma) + np.cos(gamma) - 2.0 * h2 * np.sin(gamma))
        ao_acc += np.clip(n_proj_len * (a1 + a2), 0.0, 1.0).astype(np.float32)

    ao_raw = np.clip(ao_acc / float(len(slice_axes)), 0.25, 1.0).astype(np.float32)
    ao_lo = np.clip(gaussian_filter(ao_raw, 1.0, mode="reflect"), 0.25, 1.0).astype(np.float32)
    out = cv2.resize(ao_lo, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) if scale < 0.99 else ao_lo
    out = np.clip(np.where(depth > 0, out, 1.0), 0.25, 1.0).astype(np.float32)
    out.setflags(write=False)
    with _GEOMETRY_CACHE_LOCK:
        _AO_CACHE[key] = out
        _AO_CACHE.move_to_end(key)
        while len(_AO_CACHE) > _GEOMETRY_CACHE_MAX:
            _AO_CACHE.popitem(last=False)
    return out
