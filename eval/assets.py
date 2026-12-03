"""Verified photos, cached geometry, and deterministic fixture inputs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from relight_engine.adapters.moge2 import CHECKPOINTS, MoGe2Geometry
from relight_engine.color import linear_to_srgb, srgb_to_linear
from relight_engine.contracts import CameraModel, EngineSettings, Light, LightingRig, SceneBuffers
from relight_engine.geometry import backproject_depth
from relight_engine.workflows import load_scene_artifacts

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "benchmarks/backend_upgrade_lock.json"
ARCHIVE_SHA = "7a142f0f4dcf8c6b038f91a32eee5962a12aa68e5c4ee43adf0d3059ea0f0ce0"


@dataclass(frozen=True)
class Case:
    id: str
    domain: str
    suite: str
    scene: SceneBuffers
    camera: CameraModel
    source: LightingRig
    target: LightingRig
    settings: EngineSettings
    edit: NDArray[np.bool_]
    reference: NDArray[np.float32] | None
    reference_linear: NDArray[np.float32] | None
    input_key: str
    stage_ms: dict[str, float]


def dataset(cache: Path) -> Path:
    path = cache / "test.zip"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = json.loads(LOCK.read_text())["dataset"]["url"]
        download = path.with_suffix(".part")
        with urlopen(url, timeout=120) as response, download.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        download.replace(path)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != ARCHIVE_SHA:
        raise ValueError(f"MIT archive checksum mismatch: {path}")
    return path


def decode(jpeg: bytes, max_side: int = 512) -> NDArray[np.float32]:
    with Image.open(BytesIO(jpeg)) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255


def probe_rigs(archive: ZipFile, source: str, target: str) -> tuple[LightingRig, LightingRig]:
    probes = [srgb_to_linear(decode(archive.read(path.split("/")[0] + "/probes/"
                  + Path(path).name.replace("_mip2", "_chrome256")))) for path in (source, target)]
    y, x = np.indices(probes[0].shape[:2], dtype=np.float32)
    x, y = (x - 127.5) / 127.5, (127.5 - y) / 127.5
    z = np.sqrt(np.maximum(0, 1 - x*x - y*y))
    vectors = np.stack([2*z*x, 2*z*y, 1 - 2*z*z], axis=-1)

    def estimate(index: int) -> LightingRig:
        positive = np.maximum(probes[index] - probes[1 - index], 0).mean(axis=-1)
        weight = np.where(z > 0.10, positive**4, 0)
        # Broad reflections can represent several directions. Use the strongest lobe.
        row, column = np.unravel_index(cv2.GaussianBlur(weight, (0, 0), 8).argmax(), weight.shape)
        iy, ix = int(row), int(column)
        direction = vectors[iy, ix]
        tint = probes[index][max(0, iy-4):iy+5, max(0, ix-4):ix+5].mean(axis=(0, 1))
        color = tint / max(float(tint.max()), 1e-6)
        return LightingRig(lights=(Light("probe key", "directional", direction=tuple(direction),
                                         color=tuple(color), strength=0.8, casts_shadows=True),),
                           ambient_strength=0.25)

    return estimate(0), estimate(1)


def mit_cases(cache: Path) -> list[Case]:
    variant = "moge2_small"
    model = MoGe2Geometry(variant, device="cpu", cache_dir=ROOT / ".cache/moge")
    entries = [row for row in json.loads(LOCK.read_text())["cases"] if "jpeg_member" in row]
    if len(entries) != 30 or len({row["id"] for row in entries}) != 30:
        raise ValueError("Expected the 30 distinct MIT pairs from the benchmark lock")
    results = []
    with ZipFile(dataset(cache)) as archive:
        for row in entries:
            start = perf_counter()
            a, b = (archive.read(row[name]) for name in ("jpeg_member", "reference_member"))
            for data, key in ((a, "source_sha256"), (b, "reference_sha256")):
                if hashlib.sha256(data).hexdigest() != row[key]:
                    raise ValueError(f"{row['id']} failed JPEG checksum")
            rgb, reference = decode(a), decode(b)
            source, target = probe_rigs(archive, row["jpeg_member"], row["reference_member"])
            read_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            key = f"{row['source_sha256']}-{CHECKPOINTS[variant][1]}-512-v1"
            path = cache / (key + ".npz")
            cache_hit = path.exists()
            if not cache_hit:
                pred = model.estimate(rgb)
                camera = pred.calibration.camera
                np.savez_compressed(path, depth=pred.depth.depth, normals=pred.normals,
                                    camera=[camera.fx, camera.fy, camera.cx, camera.cy])
            with np.load(path, allow_pickle=False) as geometry:
                depth, normals = geometry["depth"], geometry["normals"]
                camera = CameraModel(*geometry["camera"].tolist())
            geometry_ms = (perf_counter() - start) * 1000
            edit = depth > 0
            mask = edit.astype(np.float32)
            scene = SceneBuffers(rgb, depth, mask, mask.copy(), "metric", normals=normals,
                                 metadata={"depth": {"model_id": CHECKPOINTS[variant][0]}})
            results.append(Case(row["id"], "interior", "mit", scene, camera, source, target,
                                EngineSettings(operation="replace"), edit, reference, None,
                                row["source_sha256"] + ":" + row["reference_sha256"],
                                {"decode_and_probes": read_ms, "geometry_cache" if cache_hit else "geometry_cpu": geometry_ms}))
    model.close()
    return results


def blender_cases(root: Path) -> list[Case]:
    start = perf_counter()
    cfg = json.loads((root / "calibration.json").read_text())
    with np.load(root / "registered_geometry.npz", allow_pickle=False) as geometry:
        depth, normals = geometry["depth"], geometry["normals"]
    h, w = depth.shape
    focal = w * cfg["camera_lens_mm"] / cfg["camera_sensor_width_mm"]
    camera = CameraModel(focal, focal, (w - 1) / 2, (h - 1) / 2)
    transform = np.asarray(cfg["camera_to_world"])
    flip = np.array([1, 1, -1])
    world = (backproject_depth(depth, camera) * flip) @ transform[:3, :3].T + transform[:3, 3]
    floor = np.abs(world[..., 2]) < 1e-4
    layout = cfg.get("layout", "objects")

    def camera_point(xyz: list[float]) -> NDArray[np.float64]:
        return np.asarray(((xyz - transform[:3, 3]) @ transform[:3, :3]) * flip, np.float64)

    position = camera_point(cfg["area_light_world_positions"]["target"])
    direction = camera_point(cfg["area_light_world_aim"]) - position
    size = cfg["area_light_size"]
    # Frozen floor-only fit from the existing fixture experiment, shared across all regions.
    light = Light("fixture", "area", position=tuple(position), direction=tuple(direction),
                  area_size=(size, size), samples=16, strength=29.837581634521484)
    rig = LightingRig(ambient_strength=0, lights=(light,))
    source = decode((root / "source.png").read_bytes())
    target = np.load(root / "fixture_on_linear.npy", allow_pickle=False)
    albedo = np.full_like(source, 0.8)
    if layout == "objects":
        albedo[~floor & (world[..., 0] < 0)] = (0.64, 0.12, 0.04)
    valid = depth > 0
    timings = {"decode_and_geometry_cache": (perf_counter() - start) * 1000}
    scenes = []
    for name, edit in (("full", valid), ("objects_only", valid & ~floor)):
        scene = SceneBuffers(source, depth, valid.astype(np.float32), edit.astype(np.float32),
                             "metric", normals=normals, albedo=linear_to_srgb(albedo))
        expected = np.where(edit[..., None], target, srgb_to_linear(source)).astype(np.float32)
        scenes.append(Case(layout + "_fixture_" + name, layout, "blender", scene, camera, LightingRig(), rig,
                           EngineSettings(operation="add", renderer_mode="intrinsic"), edit,
                           linear_to_srgb(expected), expected.clip(0, 1),
                           hashlib.sha256((root / "fixture_on_linear.npy").read_bytes()).hexdigest(), timings))
    return scenes


def local_cases() -> list[Case]:
    cases = []
    domains = {"chrome", "macro_product", "architecture", "landscape"}
    for row in json.loads(LOCK.read_text())["cases"]:
        if "scene_npz" not in row or row["domain"] not in domains:
            continue
        start = perf_counter()
        scene, camera, _, _ = load_scene_artifacts((ROOT / row["scene_npz"]).parent)
        rgb = np.ascontiguousarray(scene.rgb_srgb, dtype="<f4")
        if hashlib.sha256(rgb.tobytes()).hexdigest() != row["rgb_float32_sha256"]:
            raise ValueError(f"{row['id']} failed RGB checksum")
        edit = scene.lightable_mask > 0
        rig = LightingRig(ambient_strength=0, lights=(Light("side key", "directional",
                          direction=(-0.7, 0.3, -0.65), strength=0.5),))
        cases.append(Case(row["id"], row["domain"], "local_unpaired", scene, camera, LightingRig(), rig,
                          EngineSettings(operation="add"), edit, None, None,
                          hashlib.sha256((ROOT / row["scene_npz"]).read_bytes()).hexdigest(),
                          {"decode_and_geometry_cache": (perf_counter() - start) * 1000}))
    return cases
