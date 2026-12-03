"""Replay the cached portrait and validate additive lighting without model inference.

Run from the repository root with PYTHONPATH=. and the existing render environment.
"""
from dataclasses import replace
from pathlib import Path
import argparse
import json
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from relight_engine.color import linear_to_srgb, luminance, srgb_to_linear
from relight_engine.contracts import EngineSettings, LightingRig
from relight_engine.engine import relight
from relight_engine.geometry import backproject_depth
from relight_engine.image_io import save_image
from relight_engine.workflows import load_scene_artifacts, source_calibration_from_dict, target_rig_from_dict


def panel(path, entries, columns, tile_width=180):
    tile_height = round(entries[0][1].height * tile_width / entries[0][1].width)
    stride = tile_height + 22
    board = Image.new("RGB", (columns * tile_width, stride * ((len(entries) + columns - 1) // columns)), "#202020")
    draw = ImageDraw.Draw(board)
    for i, (title, img) in enumerate(entries):
        x, y = i % columns * tile_width, i // columns * stride
        draw.text((x + 4, y + 4), title, fill="white")
        board.paste(img.resize((tile_width, tile_height), Image.Resampling.LANCZOS), (x, y + 22))
    board.save(path)


def to_image(rgb):
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def measure(rgb, original, masks, depth):
    stats = {}
    for name, mask in masks.items():
        pixels = rgb[mask]
        source = original[mask]
        stats[name] = {
            "pixels": int(mask.sum()),
            "mean_rgb": pixels.mean(axis=0).tolist(),
            "mean_gain_red": float(pixels[:, 0].mean() / max(source[:, 0].mean(), 1e-6)),
            "green_below_0.05": float(np.mean(pixels[:, 1] < 0.05)),
            "red_zero": float(np.mean(pixels[:, 0] == 0)),
            "red_p95": float(np.quantile(pixels[:, 0], .95)),
            "red_p99": float(np.quantile(pixels[:, 0], .99)),
            "any_channel_darkened_by_one_code": float(np.mean(np.any(pixels < source - 0.5 / 255, axis=-1))),
            "any_channel_clipped": float(np.mean(np.any((pixels <= 0) | (pixels >= 1), axis=-1))),
            "channel_zero_fraction": np.mean(pixels <= 0, axis=0).tolist(),
            "channel_one_fraction": np.mean(pixels >= 1, axis=0).tolist(),
            "mean_hsv_saturation": float(np.mean(np.ptp(pixels, axis=-1) / np.maximum(np.max(pixels, axis=-1), 1e-6))),
        }
    # Adjacent samples on the same background layer with nearly equal original brightness.
    edit = rgb[..., 0] - original[..., 0]
    same_wall = masks["background"][:, 1:] & masks["background"][:, :-1]
    same_wall &= np.abs(np.diff(np.log(np.maximum(depth, 1e-6)), axis=1)) < .02
    same_wall &= np.abs(np.diff(original[..., 0], axis=1)) < .015
    stats["background_p99_horizontal_edit_jump"] = float(np.quantile(np.abs(np.diff(edit, axis=1))[same_wall], .99))
    # Measure small-scale variation on pairs inside the same dark-material mask.
    jacket = masks["dark_jacket"]
    pairs = jacket[:, 1:] & jacket[:, :-1]
    gradients = np.diff(rgb[..., 0], axis=1)[pairs]
    original_gradient = np.diff(original[..., 0], axis=1)[pairs]
    stats["dark_jacket_red_gradient_correlation"] = float(np.corrcoef(gradients, original_gradient)[0, 1])
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--non-human", type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    scene, camera, _, masks = load_scene_artifacts(args.scene)
    config = json.loads(args.config.read_text())
    source = source_calibration_from_dict(config["source_calibration"]).to_rig()
    target = target_rig_from_dict(config["target_rig"])
    settings = EngineSettings(**{**config["settings"], "operation": "add"})
    fixed_config = {**config, "settings": {**config["settings"], "operation": "add"}}
    (output / "fixed_additive_rig.json").write_text(json.dumps(fixed_config, indent=2) + "\n", encoding="utf-8")
    previous = np.asarray(Image.open(args.previous).convert("RGB"), dtype=np.float32) / 255
    original = scene.rgb_srgb
    start = perf_counter()
    result = relight(scene, camera, source, target, settings, return_diagnostics=True)
    elapsed = perf_counter() - start
    corrected = np.rint(result.rgb_srgb * 255) / 255
    diagnostics = result.diagnostics
    assert diagnostics is not None
    for pixels in [corrected, *diagnostics.values()]:
        assert np.isfinite(pixels).all()
    assert np.all(corrected >= original - 0.5 / 255)
    np.testing.assert_allclose(diagnostics["before_tone_linear"], srgb_to_linear(original) + diagnostics["contribution_linear"])
    np.testing.assert_allclose(diagnostics["contribution_linear"], diagnostics["diffuse_linear"] + diagnostics["specular_linear"])

    for name, rgb in (("original", original), ("previous", previous), ("corrected", corrected)):
        save_image(output / f"{name}.png", rgb, alpha_mask=scene.alpha_mask)
    np.savez_compressed(output / "linear_diagnostics.npz", **diagnostics)
    for name, rgb in diagnostics.items():
        save_image(output / f"{name}.png", linear_to_srgb(rgb))
    # The illuminated difference map uses the same gain for every channel.
    save_image(output / "difference.png", np.clip(4 * np.abs(corrected - original), 0, 1))
    Image.fromarray(np.rint(result.shadow_visibility * 255).astype(np.uint8)).save(output / "shadow_visibility.png")
    Image.fromarray(np.rint(result.geometry_confidence * 255).astype(np.uint8)).save(output / "geometry_confidence.png")
    if scene.material_confidence is not None:
        Image.fromarray(np.rint(scene.material_confidence * 255).astype(np.uint8)).save(output / "material_confidence.png")
    else:
        # Authored material-map confidence is absent. Zero marks unavailable observations.
        Image.fromarray(np.zeros(scene.shape, np.uint8)).save(output / "material_confidence.png")

    images = [(label, to_image(rgb)) for label, rgb in (("Original", original), ("Previous", previous), ("Additive", corrected))]
    panel(output / "comparison.png", images, columns=3, tile_width=371)
    for name, box in (("silhouette", (49, 91, 130, 316)), ("dark_material", (18, 412, 103, 550))):
        crops = [(label, img.crop(box)) for label, img in images]
        panel(output / f"{name}_crop.png", crops, columns=3, tile_width=2 * (box[2] - box[0]))

    face = masks["mask_face"] > .5
    person = (masks["mask_person"] > .5).astype(np.uint8)
    inner = cv2.erode(person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
    rows = np.indices(scene.shape)[0]
    gray = original[..., 0]
    unmasked_background = person == 0
    regions = {
        "all": np.ones_like(face),
        "face": face,
        "forehead": face & (rows < 156),
        "lower_face": face & (rows >= 267),
        "original_face_shadows": face & (gray <= np.quantile(gray[face], .1)),
        "background": unmasked_background,
        "bright_background": unmasked_background & (gray > .86),
        "midtone_background": unmasked_background & (gray > .58) & (gray < .74),
        "silhouette": person.astype(bool) & ~inner,
        "inner_silhouette_band": inner & ~cv2.erode(person, np.ones((17, 17), np.uint8)).astype(bool),
        "dark_jacket": (masks["mask_jacket"] > .5) & (gray > .025) & (gray < .15),
    }
    zero_rig = LightingRig(ambient_strength=0)
    noop = relight(scene, camera, source, zero_rig, settings).rgb_srgb
    np.testing.assert_array_equal(noop, original)
    save_image(output / "zero_light.png", noop, alpha_mask=scene.alpha_mask)
    with Image.open(output / "zero_light.png") as a, Image.open(output / "original.png") as b:
        assert np.array_equal(np.asarray(a), np.asarray(b))
    report = {
        "sample_space": "decoded 8-bit sRGB, normalized to [0, 1]; fixed cached masks",
        "mask_definitions": "See regions in validate_additive_transport.py for thresholds and geometry.",
        "material_confidence": "unavailable (zero placeholder)" if scene.material_confidence is None else "cached",
        "elapsed_seconds": elapsed,
        "zero_light_exact": True,
        "original": measure(original, original, regions, scene.depth),
        "previous": measure(previous, original, regions, scene.depth),
        "corrected": measure(corrected, original, regions, scene.depth),
        "region_visibility": {key: float(result.shadow_visibility[mask].mean()) for key, mask in regions.items()},
        "region_diffuse_red_linear": {key: float(diagnostics["diffuse_linear"][mask, 0].mean()) for key, mask in regions.items()},
        "sweep": {},
        "non_human": {},
    }

    light = target.lights[0]
    face_center = np.median(backproject_depth(scene.depth, camera)[face], axis=0)
    below_offset = np.asarray(light.position) - face_center
    lateral = float(np.linalg.norm(below_offset[:2]))
    frontal = float(below_offset[2])
    positions = {
        "below": (0, -lateral, frontal), "above": (0, lateral, frontal),
        "left": (-lateral, 0, frontal), "right": (lateral, 0, frontal),
        "front": (0, 0, -float(np.linalg.norm(below_offset))),
    }
    sweep_dir = output / "sweep"
    sweep_dir.mkdir(exist_ok=True)
    for tint, color in (("red", light.color), ("white", (1, 1, 1))):
        entries = []
        for direction, offset in positions.items():
            position = tuple(face_center + offset)
            last = original
            for label, fraction in (("low", .25), ("medium", 1), ("high", 2)):
                rig = replace(zero_rig, lights=(replace(light, position=position, strength=light.strength * fraction, color=color),))
                frame = relight(scene, camera, source, rig, settings)
                assert np.isfinite(frame.rgb_srgb).all()
                assert float(np.min(frame.rgb_srgb - last)) >= -1e-6, (direction, tint, label)
                last = frame.rgb_srgb
                key = f"{tint}_{direction}_{label}"
                save_image(sweep_dir / f"{key}.png", last)
                entries.append((f"{direction} {label}", to_image(last)))
                delta = luminance(srgb_to_linear(last) - srgb_to_linear(original))
                report["sweep"][key] = {
                    "position": position,
                    "distance_to_face_center": float(np.linalg.norm(offset)),
                    "strength": light.strength * fraction,
                    "face_luma_linear_delta": float(delta[face].mean()),
                    "forehead_luma_linear_delta": float(delta[regions["forehead"]].mean()),
                    "lower_face_luma_linear_delta": float(delta[regions["lower_face"]].mean()),
                }
        panel(output / f"{tint}_sweep.png", entries, columns=3)

    for path in args.non_human:
        other, cam, _, _ = load_scene_artifacts(path)
        points = backproject_depth(other.depth, cam)
        center = np.median(points[other.depth > 0], axis=0)
        offset = center[2] * np.array([-.30, .20, -.60])
        position = tuple(center + offset)
        # Match incident light at the scene center under the metric inverse-square law.
        scale = float(np.linalg.norm(offset) / np.linalg.norm(below_offset))
        strength = light.strength * scale**2 if other.depth_kind == "metric" else light.strength
        rig = replace(zero_rig, lights=(replace(light, position=position, strength=strength,
                                                radius=light.radius * scale, color=(1, .72, .5)),))
        frame = relight(other, cam, source, rig, settings)
        np.testing.assert_array_equal(relight(other, cam, source, zero_rig, settings).rgb_srgb, other.rgb_srgb)
        out = frame.rgb_srgb
        assert np.isfinite(out).all() and np.all(out >= other.rgb_srgb)
        panel(output / f"{path.name}_comparison.png", [("Original", to_image(other.rgb_srgb)), ("Additive", to_image(out))], 2, 420)
        report["non_human"][path.name] = {
            "resolution": list(reversed(other.shape)), "zero_light_exact": True,
            "mean_srgb_increase": float(np.mean(out - other.rgb_srgb)),
            "strength": strength, "position": position,
        }
    (output / "measurements.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved fixed comparison, diagnostics, {len(report['sweep'])} sweep frames and {len(report['non_human'])} non-human comparisons to {output}")


if __name__ == "__main__":
    main()
