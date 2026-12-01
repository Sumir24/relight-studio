"""Verify the exact bytes of the photographic regression inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def verify(archive, export, output):
    lock = json.loads((ROOT / "benchmarks/backend_upgrade_lock.json").read_text())
    if export:
        output.mkdir(parents=True, exist_ok=True)
    total = 0
    with ZipFile(archive) as dataset:
        for case in lock["cases"]:
            if "scene_npz" in case:
                with np.load(ROOT / case["scene_npz"], allow_pickle=False) as data:
                    rgb = np.ascontiguousarray(data["rgb_srgb"], dtype="<f4")
                if hashlib.sha256(rgb.tobytes()).hexdigest() != case["rgb_float32_sha256"]:
                    raise ValueError(f"RGB checksum mismatch for {case['id']}")
            else:
                for role, filename_key, digest_key in (
                    ("original", "jpeg_member", "source_sha256"),
                    ("reference", "reference_member", "reference_sha256"),
                ):
                    image = dataset.read(case[filename_key])
                    if hashlib.sha256(image).hexdigest() != case[digest_key]:
                        raise ValueError(f"JPEG checksum mismatch for {case['id']} ({role})")
                    if case["id"] == export:
                        (output / f"{role}.jpg").write_bytes(image)
            total += 1
    print(f"Verified {total} locked source photographs and their paired references where available.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / ".cache/multilum/test.zip")
    parser.add_argument("--export")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/backend_upgrade_mit")
    args = parser.parse_args()
    verify(args.archive, args.export, args.out)
