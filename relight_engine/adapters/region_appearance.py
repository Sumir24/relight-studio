"""Optional region-level matting and material evidence."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..scene_policy import compose_scene_masks
from .runtime import release_device_cache, resolve_torch_device


MATTE = ("hustvl/vitmatte-small-composition-1k", "6a58ad7646403c1df626fbd746900aec7361ea1d")
SIGLIP = ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed")
DESCRIPTIONS = {
    "diffuse": "a matte diffuse surface",
    "glossy": "a glossy shiny surface",
    "metallic": "a bare metallic surface",
    "rough": "a rough textured surface",
    "translucent": "a translucent light-scattering surface",
    "reflective": "a mirror-like reflective surface",
    "uncertain": "a surface with ambiguous material",
}


def _pil(rgb):
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def _options(checkpoint, cache_dir):
    return {"revision": checkpoint[1], "cache_dir": Path(cache_dir)}


def _crop_bounds(mask, margin):
    y, x = np.where(mask > 0.1)
    if not x.size:
        return None
    h, w = mask.shape
    return slice(max(int(y.min()) - margin, 0), min(int(y.max()) + 1 + margin, h)), slice(
        max(int(x.min()) - margin, 0), min(int(x.max()) + 1 + margin, w)
    )


def refine_instance_mattes(rgb, seg, policy, *, device, cache_dir):
    """Refine SAM2 boundary bands while retaining confident interior/exterior."""
    if not seg.instance_masks:
        return
    import torch
    from transformers import AutoImageProcessor, VitMatteForImageMatting

    resolved = resolve_torch_device(torch, device)
    kwargs = _options(MATTE, cache_dir)
    processor = AutoImageProcessor.from_pretrained(MATTE[0], **kwargs)
    model = VitMatteForImageMatting.from_pretrained(MATTE[0], **kwargs).eval().to(resolved)
    try:
        masks = {}
        for name, mask in seg.instance_masks.items():
            bounds = _crop_bounds(mask, 24)
            if bounds is None:
                masks[name] = mask
                continue
            local = mask[bounds]
            h, w = local.shape
            scale = min(1, 768 / max(h, w))
            size = max(1, round(w * scale)), max(1, round(h * scale))
            small = cv2.resize(local, size, interpolation=cv2.INTER_LINEAR)
            fg = (small > 0.5).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            inside = cv2.erode(fg, kernel).astype(bool)
            outside = ~cv2.dilate(fg, kernel).astype(bool)
            if not np.any(inside) or not np.any(outside):
                masks[name] = mask
                continue
            trimap = np.full(fg.shape, 128, np.uint8)
            trimap[inside], trimap[outside] = 255, 0
            image = _pil(rgb[bounds]).resize(size, Image.Resampling.LANCZOS)
            inputs = processor(images=image, trimaps=Image.fromarray(trimap), return_tensors="pt").to(resolved)
            with torch.inference_mode():
                alpha = model(**inputs).alphas[0, 0, :size[1], :size[0]].float().cpu().numpy()
            alpha = cv2.resize(np.clip(alpha, 0, 1), (w, h), interpolation=cv2.INTER_LINEAR)
            unknown = cv2.resize((trimap == 128).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            refined = mask.copy()
            refined[bounds] = np.where(unknown, alpha, local)
            masks[name] = refined
        classes = dict(seg.masks)
        for category in {d.category for d in seg.detections}:
            classes[category] = np.maximum.reduce([masks[d.instance_id] for d in seg.detections if d.category == category])
        seg.instance_masks = masks
        seg.masks = classes
        seg.lightable_mask, seg.protected_mask = compose_scene_masks(classes, shape=rgb.shape[:2], policy=policy)
        seg.metadata["boundary_matting"] = {"model": MATTE[0], "revision": MATTE[1], "device": resolved}
    finally:
        del model
        release_device_cache(torch, resolved)


def describe_material_regions(rgb, instance_masks, *, device, cache_dir):
    """Project continuous language scores onto masks as uncalibrated evidence."""
    import torch
    from transformers import AutoModel, AutoProcessor

    resolved = resolve_torch_device(torch, device)
    kwargs = _options(SIGLIP, cache_dir)
    processor = AutoProcessor.from_pretrained(SIGLIP[0], **kwargs)
    model = AutoModel.from_pretrained(SIGLIP[0], **kwargs).eval().to(resolved)
    weights = np.zeros((len(DESCRIPTIONS), *rgb.shape[:2]), np.float32)
    mass = np.zeros(rgb.shape[:2], np.float32)
    try:
        for mask in instance_masks.values():
            bounds = _crop_bounds(mask, 2)
            if bounds is None:
                continue
            crop_mask = mask[bounds][..., None]
            crop = _pil(rgb[bounds] * crop_mask + 0.5 * (1.0 - crop_mask))
            prompts = [f"A close-up photo of {value}." for value in DESCRIPTIONS.values()]
            inputs = processor(text=prompts, images=crop, padding="max_length", return_tensors="pt").to(resolved)
            with torch.inference_mode():
                scores = model(**inputs).logits_per_image[0].float().softmax(dim=0).cpu().numpy()
            weights += scores[:, None, None] * mask
            mass += mask
    finally:
        del model
        release_device_cache(torch, resolved)
    weights /= np.maximum(mass, 1e-6)
    weights[-1, mass < 1e-6] = 1.0
    ranked = np.sort(weights[:-1], axis=0)
    confidence = np.clip((ranked[-1] - ranked[-2]) * (1 - weights[-1]) * np.minimum(mass, 1), 0, 1)
    return dict(zip(DESCRIPTIONS, weights)), confidence, {
        "model": SIGLIP[0], "revision": SIGLIP[1], "device": resolved,
        "calibrated": False, "semantics": "Region description evidence without physical BRDF calibration",
    }
