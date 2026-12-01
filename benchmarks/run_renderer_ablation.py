#!/usr/bin/env python3
"""Controlled renderer ablations over previously analysed scene artifacts.

Each case must point to a scene directory containing scene_manifest.json and
scene_buffers.npz, plus an explicitly reviewed relight config JSON. This tool
never treats an old rendered PNG as a source photograph and never runs neural
scene analysis implicitly.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relight_engine.workflows import run_scene_relight, load_scene_artifacts


ABLATIONS = {
    "ratio_baseline": {
        "renderer_mode": "ratio",
        "settings": {"detail_preservation_mode": "baseline"},
    },
    "ratio_wavelet": {
        "renderer_mode": "ratio",
        "settings": {"detail_preservation_mode": "wavelet"},
    },
    "intrinsic_baseline": {
        "renderer_mode": "intrinsic",
        "settings": {"detail_preservation_mode": "baseline"},
    },
    "intrinsic_wavelet": {
        "renderer_mode": "intrinsic",
        "settings": {"detail_preservation_mode": "wavelet"},
    },
    "forward_baseline": {
        "renderer_mode": "forward",
        "settings": {
            "detail_preservation_mode": "baseline",
            "ssss_enabled": False,
            "ssss_transmission": False,
            "ssr_enabled": False,
        },
    },
    "forward_full": {
        "renderer_mode": "forward",
        "settings": {
            "detail_preservation_mode": "wavelet",
            "ssss_enabled": True,
            "ssss_transmission": True,
            "ssr_enabled": True,
        },
    },
}


def parse_case(raw: str) -> tuple[str, Path, Path]:
    parts = raw.split("=", 2)
    if len(parts) != 3 or not parts[0].strip():
        raise ValueError("Expected CASE=SCENE_DIR=CONFIG_JSON.")
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", parts[0].strip())
    scene_dir = Path(parts[1]).expanduser().resolve()
    config_path = Path(parts[2]).expanduser().resolve()
    if not (scene_dir / "scene_manifest.json").is_file():
        raise ValueError(f"{name}: missing scene_manifest.json in {scene_dir}")
    if not (scene_dir / "scene_buffers.npz").is_file():
        raise ValueError(f"{name}: missing scene_buffers.npz in {scene_dir}")
    if not config_path.is_file():
        raise ValueError(f"{name}: config does not exist: {config_path}")
    return name, scene_dir, config_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True,
                        metavar="CASE=SCENE_DIR=CONFIG_JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablation", action="append", choices=sorted(ABLATIONS),
                        help="Repeat to select ablations. Default: all compatible modes.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--allow-structural-warnings", action="store_true",
                        help="Do not require the workflow's structural geometry gate.")
    args = parser.parse_args()

    try:
        cases = [parse_case(item) for item in args.case]
    except ValueError as exc:
        parser.error(str(exc))

    selected = args.ablation or list(ABLATIONS)
    out_root = args.out.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for case_name, scene_dir, config_path in cases:
        # Load once before rendering to validate the canonical scene contract.
        scene, camera, manifest, _ = load_scene_artifacts(scene_dir)
        source_sha = manifest.get("source_image", {}).get("sha256") or manifest.get("source_sha256")
        for ablation_name in selected:
            spec = ABLATIONS[ablation_name]
            if spec["renderer_mode"] in ("intrinsic", "forward") and scene.albedo is None:
                records.append({
                    "case": case_name, "ablation": ablation_name,
                    "status": "skipped", "reason": "scene has no albedo buffer",
                })
                continue

            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("approved_for_test") is not True:
                raise ValueError(
                    f"{case_name}: config must set approved_for_test=true after manual review."
                )
            config = copy.deepcopy(config)
            config["settings"] = {
                **dict(config.get("settings", {})),
                **spec["settings"],
            }
            config["settings"]["renderer_mode"] = spec["renderer_mode"]
            if not args.allow_structural_warnings:
                config["require_geometry_ready"] = True
            else:
                config["require_geometry_ready"] = False

            run_dir = out_root / case_name / ablation_name
            run_dir.mkdir(parents=True, exist_ok=True)
            temp_config = run_dir / "resolved_config.json"
            temp_config.write_text(json.dumps(config, indent=2), encoding="utf-8")
            output_path = run_dir / "relit.png"
            started = time.perf_counter()
            try:
                report = run_scene_relight(
                    scene_dir, temp_config, output_path,
                    renderer_mode=spec["renderer_mode"], device=args.device,
                )
                records.append({
                    "case": case_name,
                    "ablation": ablation_name,
                    "status": "rendered",
                    "renderer_mode": spec["renderer_mode"],
                    "source_sha256": source_sha,
                    "scene_manifest": str((scene_dir / "scene_manifest.json").resolve()),
                    "output": str(output_path),
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "engine_metrics": report.get("engine_metrics", {}),
                    "report": str(output_path) + ".report.json",
                })
            except Exception as exc:
                records.append({
                    "case": case_name, "ablation": ablation_name,
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                })

    rendered = sum(r["status"] == "rendered" for r in records)
    failed = sum(r["status"] == "failed" for r in records)
    report = {
        "schema_version": "1.0",
        "benchmark": "controlled_renderer_ablation",
        "status": "failed" if failed else ("passed" if rendered else "no_compatible_renders"),
        "case_count": len(cases),
        "ablation_count": len(selected),
        "rendered_count": rendered,
        "failed_count": failed,
        "records": records,
        "interpretation": [
            "All ablations for a case reuse the same saved SceneBuffers and reviewed source/target calibration.",
            "Only renderer mode and explicitly listed ablation settings are changed.",
            "A successful render is not evidence of perceptual quality; inspect paired outputs and preservation metrics.",
            "Skipped intrinsic/forward modes require a real albedo buffer; no synthetic albedo is fabricated.",
        ],
    }
    report_path = out_root / "renderer_ablation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "rendered": rendered, "failed": failed,
        "report": str(report_path),
    }, indent=2))
    return 1 if failed or not rendered else 0


if __name__ == "__main__":
    raise SystemExit(main())
