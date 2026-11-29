"""Unit tests for Phase 0 unified benchmark harness (`tools/benchmark.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from relight_engine import CameraModel, SceneBuffers  # noqa: E402
from relight_engine.workflows import serialize_scene_artifacts  # noqa: E402
from tools.benchmark import BENCHMARK_SCENES, MISSING_REAL_HUMAN_SCENES_GAP, run_benchmark  # noqa: E402


def test_benchmark_writes_schema_metrics_and_debug_maps(tmp_path: Path):
    outputs_root = tmp_path / "outputs"
    h, w = 48, 48
    cam = CameraModel(60.0, 60.0, 24.0, 24.0)
    rgb = np.full((h, w, 3), 0.45, dtype=np.float32)
    depth = np.full((h, w), 2.5, dtype=np.float32)
    depth[12:30, 12:20] = 1.4
    normals = np.zeros((h, w, 3), dtype=np.float32)
    normals[..., 2] = -1.0
    skin = np.zeros((h, w), dtype=np.float32)
    skin[4:20, 16:32] = 1.0
    scene = SceneBuffers(
        rgb_srgb=rgb,
        depth=depth,
        depth_confidence=np.ones((h, w), dtype=np.float32),
        lightable_mask=np.ones((h, w), dtype=np.float32),
        depth_kind="relative",
        normals=normals,
        geometry_confidence=np.ones((h, w), dtype=np.float32),
        semantic_masks={"face": skin},
    )
    serialize_scene_artifacts(outputs_root / "portrait_red_point_mps", scene, cam)

    json_out = tmp_path / "baseline.json"
    debug_dir = tmp_path / "debug"
    payload = run_benchmark(outputs_root, json_out, dump_debug_dir=debug_dir)

    assert json_out.is_file()
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "2.0"
    assert len(loaded["scenes"]) == 1
    assert payload["coverage_gaps"]["missing_categories"] == MISSING_REAL_HUMAN_SCENES_GAP

    rec = loaded["scenes"][0]
    assert rec["split"] == "tuning"
    for key in (
        "frame_orig_mean_luma",
        "frame_orig_p95_luma",
        "frame_orig_p99_luma",
        "frame_orig_clip_pct",
        "frame_relit_mean_luma",
        "frame_relit_p95_luma",
        "frame_relit_p99_luma",
        "frame_relit_clip_pct",
        "shadow_visibility_mean",
        "shadow_umbra_fraction_lt_0_20",
        "lap_ratio",
        "lab_delta_hue_deg",
        "lab_delta_chroma",
    ):
        assert key in rec["guard_on"]
    assert rec["guard_on_dt_s"] >= 0.0
    assert rec["guard_on_peak_py_mb"] >= 0.0
    assert rec["process_rss_mb"] > 0.0

    sc_dbg = debug_dir / "portrait_red_point_mps"
    for fname in ("skin_w.png", "eff_sd.png", "bounce.png", "shadow_visibility.png", "detail_scale.png"):
        assert (sc_dbg / fname).is_file()
    assert len(BENCHMARK_SCENES) >= 7
