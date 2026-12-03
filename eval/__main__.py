"""Run the locked CPU evaluation and write scorecards plus separate latency data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import torch

from eval.assets import Case, LOCK, ROOT, blender_cases, local_cases, mit_cases
from eval.metrics import Perceptual, Scores, score
from relight_engine.color import srgb_to_linear
from relight_engine.engine import relight


def render(case: Case, perceptual: Perceptual) -> tuple[dict[str, Any], dict[str, Any]]:
    start = perf_counter()
    result = relight(case.scene, case.camera, case.source, case.target, case.settings)
    render_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    original = case.scene.rgb_srgb
    src_linear = srgb_to_linear(original)
    ref_linear = (srgb_to_linear(case.reference) if case.reference_linear is None and case.reference is not None
                  else case.reference_linear)
    model = score(result.rgb_srgb, srgb_to_linear(result.rgb_srgb), original, src_linear,
                  case.reference, ref_linear, case.edit, perceptual)
    baseline = score(original, src_linear, original, src_linear, case.reference,
                     ref_linear, case.edit, perceptual)
    score_ms = (perf_counter() - start) * 1000
    timing = {"id": case.id, **case.stage_ms, "render_cpu": render_ms, "metrics_cpu": score_ms,
              "gpu": None}
    return {"id": case.id, "suite": case.suite, "domain": case.domain, "input": case.input_key,
            "outside_pixels": int(np.count_nonzero(~case.edit)),
            "render": rounded(model), "do_nothing": rounded(baseline)}, timing


def rounded(scores: Scores) -> Scores:
    return {key: None if value is None else round(value, 7) for key, value in scores.items()}


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for name in sorted({row["suite"] + "/" + row["domain"] for row in rows}):
        cases = [row for row in rows if row["suite"] + "/" + row["domain"] == name]
        summary: dict[str, Any] = {"count": len(cases)}
        for variant in ("render", "do_nothing"):
            means: Scores = {}
            for metric in cases[0][variant]:
                vals = [case[variant][metric] for case in cases if case[variant][metric] is not None]
                means[metric] = sum(vals) / len(vals) if vals else None
            summary[variant] = rounded(means)
        result[name] = summary
    return result


def markdown(data: dict[str, Any]) -> str:
    lines = ["# Relight Studio scorecard", "", f"Engine SHA-256 `{data['engine_sha256']}`", "",
             "Each cell shows render / do_nothing. Group rows average cases equally.",
             "A dash marks a metric with no applicable reference or pixels. Runtime is in `latency.json`.",
             "MIT uses sRGB-decoded JPGs with chrome probe lighting approximations. Blender is scored in display-range linear RGB.",
             "", "| Case or group | N | Linear MAE | Linear RMSE | LPIPS ↓ | SSIM ↑ | ΔE00 | Outside MAE | Outside LPIPS | Edge halo |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = ("linear_mae", "linear_rmse", "lpips", "ssim", "de2000", "outside_mae", "outside_lpips", "edge_halo")
    def fmt(value: float | None) -> str:
        return "—" if value is None else f"{value:.5f}"

    for name, row in (*data["groups"].items(), *((r["id"], r) for r in data["cases"])):
        cells = [f"{fmt(row['render'][k])} / {fmt(row['do_nothing'][k])}" for k in order]
        lines.append("| " + " | ".join([name, str(row.get("count", 1)), *cells]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/multilum")
    parser.add_argument("--blender", type=Path, default=ROOT / ".cache/eval/blender")
    parser.add_argument("--blender-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/eval")
    parser.add_argument("--local-cases", action="store_true", help="Include locked unpaired photographs from outputs")
    args = parser.parse_args()
    started = perf_counter()
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(ROOT / ".cache/eval/torch"))
    layouts: tuple[tuple[Path, list[str]], ...] = ((args.blender, []), (args.blender / "architecture", ["--architecture"]))
    for folder, flags in layouts:
        if not all((folder / name).is_file() for name in
                   ("registered_geometry.npz", "fixture_on_linear.npy", "source.png", "calibration.json")):
            subprocess.run([str(args.blender_python.absolute()), str(ROOT / "benchmarks/render_blender_ground_truth.py"),
                            *flags, str(folder)], check=True)
    cases = mit_cases(args.cache)
    for folder, _ in layouts:
        cases.extend(blender_cases(folder))
    if args.local_cases:
        cases += local_cases()
    perceptual = Perceptual()
    rows, timings = [], []
    for case in cases:
        row, timing = render(case, perceptual)
        rows.append(row)
        timings.append(timing)
        print(f"{case.suite}/{case.id}", flush=True)
    digest = hashlib.sha256()
    for path in sorted((ROOT / "relight_engine").rglob("*.py")):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    data = {"schema_version": 1, "engine_sha256": digest.hexdigest(),
            "benchmark_lock_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
            "groups": aggregate(rows), "cases": rows}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scorecard.json").write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    (args.output / "scorecard.md").write_text(markdown(data))
    latency = {"device": "cpu", "wall_clock_ms": (perf_counter() - started) * 1000, "cases": timings}
    (args.output / "latency.json").write_text(json.dumps(latency, indent=2) + "\n")


if __name__ == "__main__":
    main()
