"""Time cached final-quality rendering, then profile one separate warm render."""
import argparse
import cProfile
import json
from pathlib import Path
import pstats
import resource
import statistics
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relight_engine.engine import prepare_relight_session
from relight_engine.contracts import EngineSettings
from relight_engine.workflows import load_scene_artifacts, source_calibration_from_dict, target_rig_from_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-side", type=int, help="Resize the cached scene before timing final rendering.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    scene, camera, _, _ = load_scene_artifacts(args.scene)
    if args.max_side:
        from relight_engine.preview import downsample_scene_buffers_for_preview
        scene, camera = downsample_scene_buffers_for_preview(scene, camera, args.max_side)
    config = json.loads(args.config.read_text())
    source = source_calibration_from_dict(config["source_calibration"]).to_rig()
    target = target_rig_from_dict(config["target_rig"])
    settings = EngineSettings(**{**config.get("settings", {}), "quality_mode": "final"})
    session = prepare_relight_session(scene, camera, source, settings)
    session.render(target)
    timings = []
    for _ in range(args.runs):
        start = perf_counter()
        session.render(target)
        timings.append(perf_counter() - start)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "resolution_width_height": list(reversed(scene.shape)),
        "quality_mode": "final",
        "cached_render_seconds": timings,
        "median_seconds": statistics.median(timings),
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }, indent=2), flush=True)
    profiler = cProfile.Profile()
    profiler.runcall(session.render, target)
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(18)


if __name__ == "__main__":
    main()
