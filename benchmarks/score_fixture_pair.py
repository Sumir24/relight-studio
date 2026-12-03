"""Score the Blender fixture-on render after fitting one power factor on the floor."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from relight_engine.color import linear_to_srgb
from relight_engine.contracts import CameraModel, SceneBuffers, EngineSettings, Light, LightingRig
from relight_engine.engine import relight
from relight_engine.geometry import backproject_depth


def main(root):
    cfg = json.loads((root / "calibration.json").read_text())
    geom = np.load(root / "registered_geometry.npz")
    depth = geom["depth"]
    h, w = depth.shape
    focal = w * cfg["camera_lens_mm"] / cfg["camera_sensor_width_mm"]
    camera = CameraModel(focal, focal, (w - 1)/2, (h - 1)/2)
    points = backproject_depth(depth, camera)
    transform = np.array(cfg["camera_to_world"])
    flip = np.array([1, 1, -1])
    world = (points * flip) @ transform[:3, :3].T + transform[:3, 3]
    floor = np.abs(world[..., 2]) < 1e-4
    def camera_point(xyz):
        return ((xyz - transform[:3, 3]) @ transform[:3, :3]) * flip
    position = camera_point(cfg["area_light_world_positions"]["target"])
    aim = camera_point(cfg["area_light_world_aim"]) - position
    size = cfg["area_light_size"]
    light = Light("fixture", "area", position=tuple(position), direction=tuple(aim),
                  area_size=(size, size), samples=16)
    def read(filename):
        return np.asarray(Image.open(root / filename).convert("RGB"), np.float32) / 255
    source = read("source.png")
    albedo = np.full_like(source, 0.8)
    albedo[(~floor) & (world[..., 0] < 0)] = (0.64, 0.12, 0.04)
    valid = depth > 0
    scene = SceneBuffers(source, depth, valid.astype(np.float32), valid.astype(np.float32),
                         "metric", normals=geom["normals"], albedo=linear_to_srgb(albedo))
    result = relight(scene, camera, LightingRig(), LightingRig(lights=(light,), ambient_strength=0),
                     EngineSettings(operation="add", renderer_mode="intrinsic"), return_diagnostics=True)
    prediction = result.diagnostics["contribution_linear"]
    observation = np.load(root / "fixture_on_linear.npy") - np.load(root / "source_linear.npy")
    usable = valid
    fit = usable & floor
    gain = float(np.sum(prediction[fit] * observation[fit]) / np.sum(prediction[fit]**2))
    obj = usable & ~floor
    metrics = {"fitted_floor_power_scale": gain, "object_pixels": int(obj.sum()),
               "object_linear_rgb_mae": float(np.abs(prediction[obj]*gain-observation[obj]).mean()),
               "zero_fixture_object_mae": float(np.abs(observation[obj]).mean())}
    (root / "fixture_score.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
