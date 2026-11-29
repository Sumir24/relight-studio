from __future__ import annotations
import numpy as np

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)

def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


_ACES_INPUT_MAT = np.array([
    [0.59719, 0.35458, 0.04823],
    [0.07600, 0.90834, 0.01566],
    [0.02840, 0.13383, 0.83777],
], dtype=np.float32)

_ACES_OUTPUT_MAT = np.array([
    [ 1.60475, -0.53108, -0.07367],
    [-0.10208,  1.10813, -0.00605],
    [-0.00327, -0.07276,  1.07602],
], dtype=np.float32)

_AGX_INSET_MAT = np.array([
    [0.842479062253094, 0.0423282422610123, 0.0423756549057051],
    [0.0784335999999992, 0.878468636469772, 0.0784336],
    [0.0792237451477643, 0.0791661274605434, 0.879142973793104],
], dtype=np.float32)

_AGX_OUTSET_MAT = np.array([
    [ 1.19687900512017,  -0.0528968517574562, -0.0529716355144438],
    [-0.0980208811401368, 1.15190312990417,   -0.0980434501171241],
    [-0.0990297440797205, -0.0989611768448433, 1.15107367264116],
], dtype=np.float32)


def _tonemap_aces_linear(rgb_lin: np.ndarray) -> np.ndarray:
    """Midtone-calibrated Hill ACES RRT+ODT sRGB fit with smooth highlight desaturation."""
    x = np.maximum(np.asarray(rgb_lin, dtype=np.float32), 0.0)
    v = (x * np.float32(1.45)) @ _ACES_INPUT_MAT.T
    a = v * (v + np.float32(0.0245786)) - np.float32(0.000090537)
    b = v * (np.float32(0.983729) * v + np.float32(0.4329510)) + np.float32(0.238081)
    aces = np.clip((a / np.maximum(b, np.float32(1e-6))) @ _ACES_OUTPUT_MAT.T, 0.0, 1.0)
    shadow_w = np.clip((np.float32(0.10) - np.max(x, axis=-1, keepdims=True)) / np.float32(0.10), 0.0, 1.0) * np.float32(0.55)
    return np.clip(aces * (1.0 - shadow_w) + np.minimum(x, 1.0) * shadow_w, 0.0, 1.0).astype(np.float32)


def _tonemap_agx_linear(rgb_lin: np.ndarray) -> np.ndarray:
    """Midtone-calibrated AgX inset/outset log2 sigmoid with smooth highlight desaturation."""
    x = np.maximum(np.asarray(rgb_lin, dtype=np.float32), 0.0)
    val = (x * np.float32(4.2)) @ _AGX_INSET_MAT.T
    min_ev = np.float32(-10.0)
    max_ev = np.float32(6.5)
    log_v = np.clip((np.log2(np.maximum(val, np.float32(1e-10))) - min_ev) / (max_ev - min_ev), 0.0, 1.0)
    x2 = log_v * log_v
    x4 = x2 * x2
    s = (
        np.float32(15.5) * x4 * x2
        - np.float32(40.14) * x4 * log_v
        + np.float32(31.96) * x4
        - np.float32(6.868) * x2 * log_v
        + np.float32(0.4298) * x2
        + np.float32(0.1191) * log_v
        - np.float32(0.00232)
    )
    srgb_agx = np.clip(s @ _AGX_OUTSET_MAT.T, 0.0, 1.0)
    agx_lin = srgb_to_linear(srgb_agx)
    shadow_w = np.clip((np.float32(0.10) - np.max(x, axis=-1, keepdims=True)) / np.float32(0.10), 0.0, 1.0) * np.float32(0.65)
    return np.clip(agx_lin * (1.0 - shadow_w) + np.minimum(x, 1.0) * shadow_w, 0.0, 1.0).astype(np.float32)


def apply_tone_mapping(rgb_lin: np.ndarray, mode: str) -> np.ndarray:
    """Apply display tone mapping (`'aces'` or `'agx'`) returning linear RGB in [0, 1]."""
    if mode == 'aces':
        return _tonemap_aces_linear(rgb_lin)
    if mode == 'agx':
        return _tonemap_agx_linear(rgb_lin)
    return np.clip(np.asarray(rgb_lin, dtype=np.float32), 0.0, 1.0).astype(np.float32)
