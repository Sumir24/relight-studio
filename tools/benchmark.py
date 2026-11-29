#!/usr/bin/env python3
"""Phase 0 Unified Relighting Benchmark Harness (v3).

Evaluates all analyzed scenes across tuning and held-out splits, computing:
- Luminance distribution (mean, P95, P99) and highlight clipping (% > 0.98 sRGB)
- ROI texture retention (lap_rms ratio) and CIELAB hue/chroma/DeltaE shifts
- Shadow stats (shadow_visibility_mean, umbra_fraction < 0.20, partial_shadow < 0.50)
- Runtime (seconds) and peak memory (Python tracemalloc + OS RSS MB)
- Explicit documentation of missing real-photo human skin coverage gaps

Writes `benchmarks/baseline.json` (or `--out`) and optional PNG debug dumps.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import resource
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from relight_engine.calibration import compute_skin_likelihood_map  # noqa: E402
from relight_engine.contracts import EngineSettings, SceneBuffers  # noqa: E402
from relight_engine.engine import _effective_source_diffuse, _prepare_working_scene, relight  # noqa: E402
from relight_engine.geometry import prepare_geometry  # noqa: E402
from relight_engine.lighting import compute_indirect_bounce, evaluate_rig  # noqa: E402
from relight_engine.workflows import load_scene_artifacts  # noqa: E402
from tools.skin_benchmark import (  # noqa: E402
    _pos,
    _roi_mask_from_norm,
    _save_gray_png,
    build_benchmark_rigs,
    compute_roi_metrics,
)
from relight_engine.contracts import Light, LightingRig  # noqa: E402
from relight_engine.geometry import place_point_light_at_uv  # noqa: E402


BENCHMARK_SCENES: list[dict[str, Any]] = [
    # Tuning set (6 human skin + 4 regression scenes)
    {"name": "pinstripe_two_lights_mps", "kind": "human_skin", "split": "tuning", "rig_mode": "two", "roi_norm": (0.08, 0.18, 0.45, 0.56)},
    {"name": "portrait_red_point_mps", "kind": "human_skin", "split": "tuning", "rig_mode": "two", "roi_norm": (0.125, 0.185, 0.44, 0.54)},
    {"name": "watch_point_mps", "kind": "human_skin", "split": "tuning", "rig_mode": "two", "roi_norm": (0.65, 0.85, 0.10, 0.30)},
    {"name": "human_pale_closeup_mps", "kind": "human_skin", "split": "tuning", "rig_mode": "two", "roi_norm": (0.25, 0.70, 0.22, 0.78)},
    {"name": "human_studio_bangs_mps", "kind": "human_skin", "split": "tuning", "rig_mode": "two", "roi_norm": (0.35, 0.65, 0.36, 0.64)},
    {"name": "human_white_bg_jacket_mps", "kind": "human_skin", "split": "tuning", "rig_mode": "two", "roi_norm": (0.24, 0.42, 0.36, 0.56)},
    {"name": "chrome_sculpture_mps", "kind": "regression", "split": "tuning", "rig_mode": "three_chrome", "roi_norm": (0.20, 0.90, 0.15, 0.95)},
    {"name": "chrome_star_mps", "kind": "regression", "split": "tuning", "rig_mode": "three_chrome", "roi_norm": (0.25, 0.75, 0.15, 0.85)},
    {"name": "mountain_hiker_warm_v2", "kind": "regression", "split": "tuning", "rig_mode": "mountain", "roi_norm": (0.15, 0.85, 0.10, 0.90)},
    {"name": "manga_user_analysis", "kind": "regression", "split": "tuning", "rig_mode": "two", "roi_norm": (0.10, 0.90, 0.10, 0.90)},
    # Held-out set (4 diverse human skin + 2 regression scenes)
    {"name": "human_sweater_hands_mps", "kind": "human_skin", "split": "held_out", "rig_mode": "two", "roi_norm": (0.22, 0.40, 0.41, 0.60)},
    {"name": "human_moody_side_mps", "kind": "human_skin", "split": "held_out", "rig_mode": "two", "roi_norm": (0.35, 0.65, 0.35, 0.78)},
    {"name": "human_bare_shoulder_mps", "kind": "human_skin", "split": "held_out", "rig_mode": "two", "roi_norm": (0.25, 0.52, 0.38, 0.65)},
    {"name": "human_olive_profile_warm_mps", "kind": "human_skin", "split": "held_out", "rig_mode": "two", "roi_norm": (0.28, 0.52, 0.18, 0.44)},
    {"name": "user_face_red_right_product_mps", "kind": "regression", "split": "held_out", "rig_mode": "red_right_chrome", "roi_norm": (0.12, 0.80, 0.15, 0.80)},
    {"name": "depth_test_scene_hybrid_mps", "kind": "regression", "split": "held_out", "rig_mode": "two", "roi_norm": (0.10, 0.90, 0.10, 0.90)},
]

MISSING_REAL_HUMAN_SCENES_GAP = [
    "dark_skin_portrait",
    "multi_person_group",
]


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def build_rig_for_scene(
    scene: SceneBuffers,
    camera,
    rig_mode: str,
    *,
    use_bounding_sphere: bool = False,
) -> tuple[LightingRig, LightingRig]:
    if rig_mode == "red_right_chrome":
        src_rig = LightingRig(
            ambient_strength=0.40,
            lights=(Light("src_front_left", "directional", direction=(-0.45, 0.35, -0.82), strength=0.65, casts_shadows=False),),
        )
        tgt_rig = LightingRig(
            ambient_color=(0.12, 0.02, 0.02),
            ambient_strength=0.03,
            lights=(
                Light(
                    "red_right_point",
                    "point",
                    position=_pos(place_point_light_at_uv(scene, camera, 0.88, 0.42, use_bounding_sphere=use_bounding_sphere)),
                    color=(1.0, 0.02, 0.02),
                    strength=5.4,
                    radius=0.14,
                    casts_shadows=True,
                ),
            ),
        )
        return src_rig, tgt_rig
    return build_benchmark_rigs(scene, camera, rig_mode, use_bounding_sphere=use_bounding_sphere)


def compute_shadow_and_frame_metrics(scene: SceneBuffers, res) -> dict[str, float]:
    """Compute full-frame luminance/clipping stats and shadow umbra fractions."""
    orig = np.clip(np.asarray(scene.rgb_srgb, dtype=np.float32), 0.0, 1.0)
    rel = np.clip(np.asarray(res.rgb_srgb, dtype=np.float32), 0.0, 1.0)

    def _luma(img: np.ndarray) -> np.ndarray:
        return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)

    yo = _luma(orig)
    yr = _luma(rel)
    vis = np.clip(np.asarray(res.shadow_visibility, dtype=np.float32), 0.0, 1.0)
    active = (scene.depth > 0) & (scene.lightable_mask > 0.05)
    if scene.protected_mask is not None:
        active = active & (scene.protected_mask < 0.95)
    if not np.any(active):
        active = np.ones(scene.shape, dtype=bool)

    vis_active = vis[active]
    return {
        "frame_orig_mean_luma": float(np.mean(yo)),
        "frame_orig_p95_luma": float(np.percentile(yo, 95)),
        "frame_orig_p99_luma": float(np.percentile(yo, 99)),
        "frame_orig_clip_pct": float(np.mean(np.max(orig, axis=-1) > 0.98) * 100.0),
        "frame_relit_mean_luma": float(np.mean(yr)),
        "frame_relit_p95_luma": float(np.percentile(yr, 95)),
        "frame_relit_p99_luma": float(np.percentile(yr, 99)),
        "frame_relit_clip_pct": float(np.mean(np.max(rel, axis=-1) > 0.98) * 100.0),
        "shadow_visibility_mean": float(np.mean(vis_active)),
        "shadow_visibility_min": float(np.min(vis_active)),
        "shadow_umbra_fraction_lt_0_20": float(np.mean(vis_active < 0.20)),
        "shadow_partial_fraction_lt_0_50": float(np.mean(vis_active < 0.50)),
    }


def make_settings(*, guard_on: bool, preset: str = "baseline") -> EngineSettings:
    s = EngineSettings.studio_3d()
    extra: dict[str, Any] = {}
    if preset == "baseline":
        extra.update({
            "physical_bounce": False,
            "fixed_subject_falloff": False,
            "bounding_sphere_light_placement": False,
            "micro_normal_bump": 0.05,
            "micro_bump_edge_halftone_suppress": False,
            "area_light_min_samples": 0,
            "area_light_jitter": False,
            "confidence_gated_shadow_floors": False,
            "shadow_marcher": "legacy",
            "shadow_contact_pass": False,
            "shadow_pcss_projected": False,
            "ao_mode": "legacy",
            "bounce_visibility": False,
            "textured_conductor_calibration": False,
            "ssss_enabled": False,
            "ssss_transmission": False,
            "ssr_enabled": False,
            "burley_diffuse": False,
            "kulla_conty_multiscatter": False,
            "specular_aa": False,
            "dark_trough_recovery": False,
        })
    elif preset == "phase2":
        extra.update({
            "shadow_marcher": "legacy",
            "shadow_contact_pass": False,
            "shadow_pcss_projected": False,
            "ao_mode": "legacy",
            "bounce_visibility": False,
            "textured_conductor_calibration": False,
            "ssss_enabled": False,
            "ssss_transmission": False,
            "ssr_enabled": False,
            "burley_diffuse": False,
            "kulla_conty_multiscatter": False,
            "specular_aa": False,
            "dark_trough_recovery": False,
        })
    elif preset in ("phase3", "phase4"):
        extra.update({
            "textured_conductor_calibration": False,
            "ssss_enabled": False,
            "ssss_transmission": False,
            "ssr_enabled": False,
            "burley_diffuse": False,
            "kulla_conty_multiscatter": False,
            "specular_aa": False,
            "dark_trough_recovery": False,
        })
    elif preset == "phase5_aces":
        extra.update({
            "renderer_mode": "forward",
            "tone_mapping": "aces",
            "textured_conductor_calibration": False,
            "ssss_enabled": False,
            "ssss_transmission": False,
            "ssr_enabled": False,
            "burley_diffuse": False,
            "kulla_conty_multiscatter": False,
            "specular_aa": False,
            "dark_trough_recovery": False,
        })
    elif preset == "phase5_agx":
        extra.update({
            "renderer_mode": "forward",
            "tone_mapping": "agx",
            "textured_conductor_calibration": False,
            "ssss_enabled": False,
            "ssss_transmission": False,
            "ssr_enabled": False,
            "burley_diffuse": False,
            "kulla_conty_multiscatter": False,
            "specular_aa": False,
            "dark_trough_recovery": False,
        })
    elif preset == "phase6":
        extra.update({
            "dark_trough_recovery": False,
        })
    # preset == "phase9" uses unmodified EngineSettings.studio_3d() shipped defaults!
    sf = replace(s.skin_fidelity, enabled=guard_on)
    if preset in ("phase4", "phase5_aces", "phase5_agx", "phase6", "phase9"):
        sf = replace(sf, detail_exponent=0.875)
    return replace(s, **extra, skin_fidelity=sf)


def _dump_debug_maps(
    sc_dir: Path,
    scene: SceneBuffers,
    camera,
    src_rig: LightingRig,
    tgt_rig: LightingRig,
    res,
    settings: EngineSettings,
) -> None:
    work = _prepare_working_scene(scene, settings, camera=camera)
    pts, nrm, _ = prepare_geometry(work, camera)
    sd_src, _, _ = evaluate_rig(work, camera, pts, nrm, src_rig, settings)
    eff_sd = _effective_source_diffuse(work, nrm, sd_src, settings)
    td, _, _ = evaluate_rig(work, camera, pts, nrm, tgt_rig, settings)
    bounce = compute_indirect_bounce(work, pts, nrm, td, settings)
    skin_w = compute_skin_likelihood_map(
        scene.rgb_srgb,
        semantic_masks=scene.semantic_masks,
        depth=work.depth,
        material_maps={"metalness": work.metalness} if work.metalness is not None else None,
    )
    detail_scale = np.ones(scene.shape, dtype=np.float32)
    if np.any(skin_w > 0.0):
        eps = 1e-4
        y_src = np.maximum(0.2126 * scene.rgb_srgb[..., 0] + 0.7152 * scene.rgb_srgb[..., 1] + 0.0722 * scene.rgb_srgb[..., 2], eps)
        y_rel = np.maximum(0.2126 * res.rgb_srgb[..., 0] + 0.7152 * res.rgb_srgb[..., 1] + 0.0722 * res.rgb_srgb[..., 2], eps)
        raw_ratio = np.minimum(1.0, y_src / y_rel)
        p = float(settings.skin_fidelity.detail_exponent)
        d_floor = float(settings.skin_fidelity.detail_floor)
        d_skin = np.maximum(np.power(raw_ratio, p), d_floor)
        detail_scale = ((1.0 - skin_w) * 1.0 + skin_w * d_skin).astype(np.float32)

    _save_gray_png(skin_w, sc_dir / "skin_w.png", scale_max=1.0)
    overlay = np.clip(
        scene.rgb_srgb * (1.0 - 0.45 * skin_w[..., None])
        + np.array([0.1, 0.85, 0.35], dtype=np.float32)[None, None, :] * (0.45 * skin_w[..., None]),
        0.0,
        1.0,
    )
    sc_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(sc_dir / "skin_overlay.png")
    _save_gray_png(eff_sd, sc_dir / "eff_sd.png", scale_max=1.5)
    _save_gray_png(bounce, sc_dir / "bounce.png", scale_max=0.5)
    _save_gray_png(res.shadow_visibility, sc_dir / "shadow_visibility.png", scale_max=1.0)
    _save_gray_png(detail_scale, sc_dir / "detail_scale.png", scale_max=1.0)


def run_benchmark(
    outputs_root: Path,
    json_out: Path,
    dump_debug_dir: Path | None = None,
    *,
    preset: str = "baseline",
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    missing_scenes: list[str] = []
    use_sphere = preset in ("phase2", "phase3", "phase4", "phase5_aces", "phase5_agx", "phase6", "phase9")

    for spec in BENCHMARK_SCENES:
        name = spec["name"]
        scene_dir = outputs_root / name
        if not (scene_dir / "scene_manifest.json").is_file():
            missing_scenes.append(name)
            continue

        scene, camera, _, _ = load_scene_artifacts(scene_dir)
        src_rig, tgt_rig = build_rig_for_scene(
            scene, camera, spec["rig_mode"], use_bounding_sphere=use_sphere
        )
        roi_mask = _roi_mask_from_norm(scene.shape, spec["roi_norm"])

        s_off = make_settings(guard_on=False, preset=preset)
        if s_off.renderer_mode == "forward" and scene.albedo is None:
            s_off = replace(s_off, renderer_mode="ratio")
        tracemalloc.start()
        t0 = time.perf_counter()
        res_off = relight(scene, camera, src_rig, tgt_rig, s_off)
        dt_off = time.perf_counter() - t0
        _, peak_off_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        roi_off = compute_roi_metrics(scene.rgb_srgb, res_off.rgb_srgb, roi_mask)
        frame_off = compute_shadow_and_frame_metrics(scene, res_off)

        s_on = make_settings(guard_on=True, preset=preset)
        if s_on.renderer_mode == "forward" and scene.albedo is None:
            s_on = replace(s_on, renderer_mode="ratio")
        tracemalloc.start()
        t1 = time.perf_counter()
        res_on = relight(scene, camera, src_rig, tgt_rig, s_on)
        dt_on = time.perf_counter() - t1
        _, peak_on_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        roi_on = compute_roi_metrics(scene.rgb_srgb, res_on.rgb_srgb, roi_mask)
        frame_on = compute_shadow_and_frame_metrics(scene, res_on)

        skin_w = compute_skin_likelihood_map(
            scene.rgb_srgb,
            semantic_masks=scene.semantic_masks,
            depth=scene.depth,
            material_maps={"metalness": scene.metalness} if scene.metalness is not None else None,
            min_skin_confidence=float(s_on.skin_fidelity.min_skin_confidence),
        )
        non_skin = skin_w == 0.0
        non_skin_max_diff = (
            float(np.max(np.abs(res_on.rgb_srgb[non_skin] - res_off.rgb_srgb[non_skin])))
            if np.any(non_skin)
            else 0.0
        )
        if dump_debug_dir is not None:
            _dump_debug_maps(dump_debug_dir / name, scene, camera, src_rig, tgt_rig, res_on, s_on)

        records.append({
            "scene": name,
            "kind": spec["kind"],
            "split": spec["split"],
            "rig_mode": spec["rig_mode"],
            "resolution": [int(scene.shape[1]), int(scene.shape[0])],
            "roi_norm": list(spec["roi_norm"]),
            "guard_off_dt_s": round(dt_off, 3),
            "guard_on_dt_s": round(dt_on, 3),
            "guard_off_peak_py_mb": round(peak_off_bytes / (1024.0 * 1024.0), 2),
            "guard_on_peak_py_mb": round(peak_on_bytes / (1024.0 * 1024.0), 2),
            "process_rss_mb": round(_rss_mb(), 2),
            "guard_off": {**roi_off, **frame_off},
            "guard_on": {**roi_on, **frame_on},
            "non_skin_max_diff": non_skin_max_diff,
        })

    phase_label = {
        "phase2": "phase2_tier1_physics",
        "phase3": "phase3_shadow_marching",
        "phase4": "phase4_skin_fidelity",
        "phase5_aces": "phase5_forward_aces",
        "phase5_agx": "phase5_forward_agx",
        "phase6": "phase6_sss_ssr_materials",
        "phase9": "phase9_default_flip_final",
    }.get(preset, "phase0_v3_baseline")
    payload = {
        "schema_version": "2.0",
        "phase": phase_label,
        "preset": preset,
        "scenes": records,
        "missing_scene_dirs": missing_scenes,
        "coverage_gaps": {
            "real_human_scenes_present": sum(1 for r in records if r["kind"] == "human_skin"),
            "real_human_scenes_tuning": sum(1 for r in records if r["kind"] == "human_skin" and r["split"] == "tuning"),
            "real_human_scenes_held_out": sum(1 for r in records if r["kind"] == "human_skin" and r["split"] == "held_out"),
            "real_human_scenes_target": "11-15 (10 currently present: 6 tuning, 4 held-out)",
            "missing_categories": MISSING_REAL_HUMAN_SCENES_GAP,
            "note": "Dark-skin and multi-person group photographs are not yet present in the uploaded set; gap flagged rather than synthesizing fake human photos.",
        },
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 unified relighting benchmark (v3).")
    parser.add_argument("--outputs-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "baseline.json")
    parser.add_argument("--dump-debug", type=Path, default=None, help="Optional directory for debug PNG dumps.")
    parser.add_argument("--preset", choices=("baseline", "phase2", "phase3", "phase4", "phase5_aces", "phase5_agx", "phase6", "phase9"), default="baseline")
    args = parser.parse_args()
    payload = run_benchmark(
        args.outputs_root, args.out, dump_debug_dir=args.dump_debug, preset=args.preset
    )
    print(f"Wrote {len(payload['scenes'])} scene benchmarks to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
