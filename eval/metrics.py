"""Reference and preservation metrics on registered images."""
from __future__ import annotations

from typing import TypeAlias

import lpips
import numpy as np
import torch
from numpy.typing import NDArray
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity

RGB: TypeAlias = NDArray[np.float32]
Mask: TypeAlias = NDArray[np.bool_]
Scores = dict[str, float | None]


class Perceptual:
    def __init__(self) -> None:
        self.model = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()

    def distance(self, prediction: RGB, reference: RGB) -> float:
        # AlexNet requires at least 32 pixels along each dimension.
        def tensor(image: RGB) -> torch.Tensor:
            rgb = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
            size = tuple(max(32, dim) for dim in image.shape[:2])
            if size != image.shape[:2]:
                rgb = torch.nn.functional.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
            return torch.as_tensor(rgb)
        with torch.inference_mode():
            return float(self.model(tensor(prediction), tensor(reference), normalize=True).item())


def rgb_errors(delta: RGB) -> tuple[float, float]:
    return float(np.mean(np.abs(delta), dtype=np.float64)), float(np.sqrt(np.mean(delta**2, dtype=np.float64)))


def edge_halo(error: RGB, edit: Mask) -> float | None:
    """Mean absolute error-gradient across horizontal and vertical edit-mask boundaries."""
    differences = [np.diff(error, axis=axis)[np.diff(edit, axis=axis)] for axis in (0, 1)]
    if not any(part.size for part in differences):
        return None
    return float(np.mean(np.abs(np.concatenate(differences)), dtype=np.float64))


def score(
    prediction: RGB, prediction_linear: RGB, source: RGB, source_linear: RGB,
    target: RGB | None, target_linear: RGB | None, edit: Mask, perceptual: Perceptual,
) -> Scores:
    out_delta = (prediction_linear - source_linear)[~edit]
    preservation = rgb_errors(out_delta)[0] if out_delta.size else None
    outside_lpips = None
    if out_delta.size:
        pred_outside = np.where(edit[..., None], 0.5, prediction).astype(np.float32)
        src_outside = np.where(edit[..., None], 0.5, source).astype(np.float32)
        outside_lpips = perceptual.distance(pred_outside, src_outside)
    results: Scores = {
        "linear_mae": None, "linear_rmse": None, "ssim": None, "lpips": None, "de2000": None,
        "outside_mae": preservation, "outside_lpips": outside_lpips,
        "edge_halo": None,
    }
    if target is not None and target_linear is not None:
        delta = prediction_linear - target_linear
        results["linear_mae"], results["linear_rmse"] = rgb_errors(delta)
        results["edge_halo"] = edge_halo(delta, edit)
        results["lpips"] = perceptual.distance(prediction, target)
        results["ssim"] = float(structural_similarity(prediction, target, data_range=1,
                                                       channel_axis=-1, gaussian_weights=True,
                                                       sigma=1.5, use_sample_covariance=False))
        results["de2000"] = float(np.mean(deltaE_ciede2000(rgb2lab(prediction), rgb2lab(target)), dtype=np.float64))
    return results
