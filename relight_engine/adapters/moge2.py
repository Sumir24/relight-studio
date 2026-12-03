"""MoGe-2 visible-surface geometry in Relight Studio camera coordinates."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..contracts import CameraModel
from ..geometry import backproject_depth
from .camera import CameraCalibration
from .depth_anything_hf import DepthPrediction
from .runtime import memory_snapshot, release_device_cache, resolve_torch_device


CHECKPOINTS = {
    "moge2_large": ("Ruicheng/moge-2-vitl-normal", "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"),
    "moge2_small": ("Ruicheng/moge-2-vits-normal", "26b477f41595707c5db6770294c0d1721e8ed4ed"),
}


@dataclass
class GeometryPrediction:
    depth: DepthPrediction
    calibration: CameraCalibration
    points: np.ndarray
    normals: np.ndarray
    validity: np.ndarray


def convert_geometry(output, shape) -> GeometryPrediction:
    """Convert normalized OpenCV intrinsics and reject misregistered output."""
    h, w = shape
    k = np.asarray(output["intrinsics"])
    z = np.asarray(output["depth"], dtype=np.float32)
    points = np.asarray(output["points"], dtype=np.float32)
    normals = np.asarray(output["normal"], dtype=np.float32)
    mask = np.asarray(output["mask"], dtype=bool)
    if k.shape != (3, 3) or z.shape != shape or mask.shape != shape or points.shape != (h, w, 3) or normals.shape != points.shape:
        raise ValueError("MoGe output is not registered to the input.")
    camera = CameraModel(float(k[0, 0] * w), float(k[1, 1] * h),
                         float(k[0, 2] * w - 0.5), float(k[1, 2] * h - 0.5))
    camera.validate()
    valid = mask & np.isfinite(z) & (z > 0) & np.isfinite(points).all(axis=-1)
    if not np.any(valid):
        raise ValueError("MoGe did not return any valid visible geometry.")
    z = np.where(valid, z, 0)
    axes = np.array([1, -1, 1], np.float32)
    points = np.where(valid[..., None], points, 0) * axes
    expected = backproject_depth(z, camera)
    error = np.max(np.abs(points - expected), axis=-1) / np.maximum(z, 1e-6)
    if np.any(error[valid] > 2e-4):
        raise ValueError("MoGe points do not reproject to the input pixel grid.")
    normals = np.where(np.isfinite(normals), normals, 0) * axes
    lengths = np.linalg.norm(normals, axis=-1)
    usable_normals = valid & (lengths > 1e-6)
    normals /= np.maximum(lengths[..., None], 1e-6)
    normals[np.sum(normals * points, axis=-1) > 0] *= -1
    normals[~usable_normals] = (0, 0, -1)
    hfov = float(np.degrees(2 * np.arctan(w / (2 * camera.fx))))
    calibration = CameraCalibration(camera, "moge2", hfov, False, "Single-image camera estimate.")
    confidence = valid.astype(np.float32)
    depth = DepthPrediction(z, confidence, "metric", {
        "scale": "estimated_metric",
        "confidence_source": "binary model validity; not calibrated",
        "projection_max_relative_error": float(np.max(error[valid])),
    })
    return GeometryPrediction(depth, calibration, points, normals, valid)


class MoGe2Geometry:
    def __init__(self, variant="moge2_large", *, device="auto", hfov=None, cache_dir=None):
        self.model_id, self.revision = CHECKPOINTS[variant]
        self.device_requested = device
        self.hfov = hfov
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._torch = self._model = self._device = None

    def estimate(self, rgb_srgb):
        import torch
        from huggingface_hub import hf_hub_download
        from moge.model.v2 import MoGeModel

        self._torch = torch
        self._device = resolve_torch_device(torch, self.device_requested)
        if self._model is None:
            local = None
            if self.cache_dir is not None:
                local = self.cache_dir / f"{self.model_id.split('/')[-1]}-{self.revision[:7]}.pt"
            if local is None or not local.is_file():
                local = hf_hub_download(self.model_id, "model.pt", revision=self.revision, cache_dir=self.cache_dir)
            self._model = MoGeModel.from_pretrained(str(local)).eval()
        image = torch.from_numpy(np.ascontiguousarray(rgb_srgb)).permute(2, 0, 1)
        try:
            output = self._infer(image)
        except (RuntimeError, NotImplementedError) as exc:
            if self._device != "mps":
                raise
            self._device = "cpu"
            release_device_cache(torch, "mps")
            output = self._infer(image)
            fallback_reason = str(exc)
        else:
            fallback_reason = None
        result = convert_geometry(output, rgb_srgb.shape[:2])
        result.depth.metadata.update(model_id=self.model_id, revision=self.revision,
                                     device=self._device, device_fallback_reason=fallback_reason)
        if self.hfov is not None:
            result.calibration = CameraCalibration(
                result.calibration.camera, "supplied_fov", result.calibration.horizontal_fov_degrees,
                False, "Camera intrinsics constrained by supplied horizontal FOV.",
            )
        return result

    def _infer(self, image):
        self._model.to(self._device)
        with self._torch.inference_mode():
            result = self._model.infer(image, fov_x=self.hfov, use_fp16=False)
        return {key: tensor.detach().cpu().numpy() for key, tensor in result.items()}

    def runtime_snapshot(self):
        return memory_snapshot(self._torch, self._device) if self._torch is not None else {}

    def close(self):
        self._model = None
        if self._torch is not None:
            return release_device_cache(self._torch, self._device)
        return {}
