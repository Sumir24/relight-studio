"""Render each saved fixture configuration on each analyzed scene."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relight_engine.workflows import run_scene_relight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({s.name for s in args.scene}) != len(args.scene) or len({p.stem for p in args.config}) != len(args.config):
        parser.error("Scene names and preset names must each be unique within the batch")
    revision = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    failed = False
    for scene in args.scene:
        folder = args.output / scene.name
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with (scene / "scene_buffers.npz").open("rb") as buffers:
                scene_hash = hashlib.file_digest(buffers, "sha256").hexdigest()
        except OSError as exc:
            print(exc, file=sys.stderr)
            failed = True
            continue
        for preset in args.config:
            path = folder / (preset.stem + ".png")
            try:
                report = run_scene_relight(scene, preset, path)
                report.update(scene_buffers_sha256=scene_hash, preset_sha256=hashlib.sha256(preset.read_bytes()).hexdigest(),
                              engine_revision=revision, preset=json.loads(preset.read_text()))
                Path(str(path) + ".report.json").write_text(json.dumps(report, indent=2))
                print(path, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
            except (ValueError, OSError) as exc:
                print(f"{scene} / {preset}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
