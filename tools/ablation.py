#!/usr/bin/env python3
"""Phase 1 Single-Factor Ablation Study (v3) across all human scenes.

Disables each candidate mechanism one at a time relative to `studio_3d()` (with
`skin_fidelity` off to isolate the raw engine behavior) and attributes shares of
skin brightness gain (`rel_y - orig_y`), `lap_rms` inflation (`lap_ratio - 1.0`),
and shadow visibility shift across all human scenes. Writes `benchmarks/ablation.md`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import argparse
import os
from pathlib import Path
import sys
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from relight_engine.contracts import EngineSettings, SkinFidelityParams  # noqa: E402
from relight_engine.engine import prepare_relight_session, relight  # noqa: E402
from relight_engine.workflows import load_scene_artifacts  # noqa: E402
from tools.benchmark import (  # noqa: E402
    BENCHMARK_SCENES,
    build_rig_for_scene,
    compute_shadow_and_frame_metrics,
)
from tools.skin_benchmark import _roi_mask_from_norm, compute_roi_metrics  # noqa: E402


@dataclass(frozen=True)
class AblationCase:
    key: str
    label: str
    env_overrides: dict[str, str]
    settings_fn: Callable[[], EngineSettings]


_PHASE2_OVERRIDES: dict[str, object] = {}


def _base_settings(**overrides) -> EngineSettings:
    merged = {**_PHASE2_OVERRIDES, **overrides}
    return EngineSettings.studio_3d(skin_fidelity=SkinFidelityParams(enabled=False), **merged)


ABLATION_CASES: list[AblationCase] = [
    AblationCase(
        key="baseline_studio3d",
        label="Baseline (`studio_3d()`, guard off)",
        env_overrides={},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="eff_sd_floor",
        label="1. `eff_sd` source floor (`RELIGHT_ABLATE_EFF_SD_FLOOR=1`)",
        env_overrides={"RELIGHT_ABLATE_EFF_SD_FLOOR": "1"},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="no_source_shading_blend",
        label="1b. Disable `source_shading` blend & SH fit (`blend=0`, `auto_sh=False`)",
        env_overrides={},
        settings_fn=lambda: _base_settings(source_shading_blend=0.0, auto_sh_source=False),
    ),
    AblationCase(
        key="no_sss_wrap",
        label="2. Disable subsurface wrap (`RELIGHT_ABLATE_NO_SSS_WRAP=1`)",
        env_overrides={"RELIGHT_ABLATE_NO_SSS_WRAP": "1"},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="no_indirect_bounce",
        label="3. Disable `compute_indirect_bounce` (`indirect_bounce_strength=0`)",
        env_overrides={},
        settings_fn=lambda: _base_settings(indirect_bounce_strength=0.0),
    ),
    AblationCase(
        key="no_preserve_fill",
        label="4. Disable `preserve_fill_balance` ambient (`preserve_fill_balance=0`)",
        env_overrides={},
        settings_fn=lambda: _base_settings(preserve_fill_balance=0.0),
    ),
    AblationCase(
        key="additive_texture",
        label="5. Decouple multiplicative texture scaling (`RELIGHT_ABLATE_ADDITIVE_TEXTURE=1`)",
        env_overrides={"RELIGHT_ABLATE_ADDITIVE_TEXTURE": "1"},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="no_wavelet",
        label="5b. Disable wavelet detail lock (`detail_preservation_mode='baseline'`)",
        env_overrides={},
        settings_fn=lambda: _base_settings(detail_preservation_mode="baseline"),
    ),
    AblationCase(
        key="no_glare_sep",
        label="6a. Disable residual glare separation (`RELIGHT_ABLATE_NO_GLARE_SEP=1`)",
        env_overrides={"RELIGHT_ABLATE_NO_GLARE_SEP": "1"},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="no_chroma_anchor",
        label="6b. Disable perceptual color anchor (`RELIGHT_ABLATE_NO_CHROMA_ANCHOR=1`)",
        env_overrides={"RELIGHT_ABLATE_NO_CHROMA_ANCHOR": "1"},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="no_shadow_floors",
        label="7. Disable shadow floors (`fg_self_floor`, `org_floor`, `sil_floor`)",
        env_overrides={"RELIGHT_ABLATE_NO_SHADOW_FLOORS": "1"},
        settings_fn=lambda: _base_settings(),
    ),
    AblationCase(
        key="no_micro_normal_bump",
        label="8. Disable `micro_normal_bump` (`micro_normal_bump=0.0`)",
        env_overrides={},
        settings_fn=lambda: _base_settings(micro_normal_bump=0.0),
    ),
]


def _run_with_env(
    case: AblationCase,
    scene,
    camera,
    src_rig,
    tgt_rig,
    roi_mask: np.ndarray,
    session=None,
) -> dict[str, float]:
    prev: dict[str, str | None] = {k: os.environ.get(k) for k in case.env_overrides}
    try:
        for k, v in case.env_overrides.items():
            os.environ[k] = v
        cfg = case.settings_fn()
        if session is not None and cfg.micro_normal_bump == session.base_settings.micro_normal_bump:
            res = session.render(tgt_rig, cfg)
        else:
            res = relight(scene, camera, src_rig, tgt_rig, cfg)
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    roi_m = compute_roi_metrics(scene.rgb_srgb, res.rgb_srgb, roi_mask)
    sh_m = compute_shadow_and_frame_metrics(scene, res)
    return {**roi_m, **sh_m}


def run_ablation(outputs_root: Path, md_out: Path, *, preset: str = "baseline") -> str:
    global _PHASE2_OVERRIDES
    if preset in ("phase2", "phase3", "phase4"):
        _PHASE2_OVERRIDES = {
            "physical_bounce": True,
            "fixed_subject_falloff": True,
            "bounding_sphere_light_placement": True,
            "micro_normal_bump": 0.0,
            "micro_bump_edge_halftone_suppress": True,
            "area_light_min_samples": 16,
            "area_light_jitter": True,
            "confidence_gated_shadow_floors": True,
        }
        if preset in ("phase3", "phase4"):
            _PHASE2_OVERRIDES.update({
                "shadow_marcher": "hiz",
                "shadow_hiz_steps": 96,
                "shadow_contact_pass": True,
                "shadow_pcss_projected": True,
                "ao_mode": "gtao",
                "bounce_visibility": True,
            })
    else:
        _PHASE2_OVERRIDES = {}
    use_sphere = preset in ("phase2", "phase3", "phase4")
    human_specs = [
        s for s in BENCHMARK_SCENES
        if s["kind"] == "human_skin" and (outputs_root / s["name"] / "scene_manifest.json").is_file()
    ]
    loaded = {}
    base_cfg = _base_settings()
    for spec in human_specs:
        name = spec["name"]
        scene, camera, _, _ = load_scene_artifacts(outputs_root / name)
        src_rig, tgt_rig = build_rig_for_scene(scene, camera, spec["rig_mode"], use_bounding_sphere=use_sphere)
        roi_mask = _roi_mask_from_norm(scene.shape, spec["roi_norm"])
        session = prepare_relight_session(scene, camera, src_rig, base_cfg)
        loaded[name] = (scene, camera, src_rig, tgt_rig, roi_mask, session)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for case in ABLATION_CASES:
        results[case.key] = {}
        for spec in human_specs:
            name = spec["name"]
            scene, camera, src_rig, tgt_rig, roi_mask, session = loaded[name]
            results[case.key][name] = _run_with_env(case, scene, camera, src_rig, tgt_rig, roi_mask, session=session)

    base = results["baseline_studio3d"]
    lines: list[str] = [
        "# Phase 1 Single-Factor Ablation Report (v3)",
        "",
        f"Evaluated across **{len(human_specs)} real human scenes** (`studio_3d()`, `skin_fidelity.enabled=False` to isolate base mechanisms).",
        "",
        "## Baseline Error to Attribute",
        "",
        "| Scene (Skin ROI) | Split | `orig_y` | `relit_y` | Brightness Gain (`ΔY`) | `lap_ratio` | `lap_rms` Inflation | `vis_mean` | `umbra<0.20` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for spec in human_specs:
        name = spec["name"]
        m = base[name]
        lines.append(
            f"| `{name}` | `{spec['split']}` | `{m['orig_mean_luma']:.3f}` | `{m['relit_mean_luma']:.3f}` | "
            f"`{m['brightness_delta']:+.3f}` | `{m['lap_ratio']:.3f}` | `{(m['lap_ratio'] - 1.0)*100:+.1f}%` | "
            f"`{m['shadow_visibility_mean']:.3f}` | `{m['shadow_umbra_fraction_lt_0_20']*100:.1f}%` |"
        )

    lines.extend([
        "",
        "## Single-Factor Ablation Attribution",
        "",
        "Shares are `(baseline_err - ablated_err) / baseline_err` across scenes with positive baseline error (positive = mechanism contributes to error; negative = mechanism suppresses error). `Δvis_mean` and `Δumbra` report `ablated - baseline`.",
        "",
        "| Mechanism Ablated | Mean ΔY Share (%) | Mean `lap_rms` Inflation Share (%) | Mean ΔY (`base`→`abl`) | Mean `lap_ratio` | `Δvis_mean` | `Δumbra<0.20` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for case in ABLATION_CASES[1:]:
        row = results[case.key]
        dy_shares = []
        lap_shares = []
        base_dys = []
        abl_dys = []
        abl_laps = []
        d_vis = []
        d_umbra = []
        for spec in human_specs:
            name = spec["name"]
            b = base[name]
            m = row[name]
            b_dy = b["brightness_delta"]
            m_dy = m["brightness_delta"]
            b_lap_inf = b["lap_ratio"] - 1.0
            m_lap_inf = m["lap_ratio"] - 1.0
            if abs(b_dy) > 0.01:
                dy_shares.append((b_dy - m_dy) / b_dy * 100.0)
            if abs(b_lap_inf) > 0.01:
                lap_shares.append((b_lap_inf - m_lap_inf) / b_lap_inf * 100.0)
            base_dys.append(b_dy)
            abl_dys.append(m_dy)
            abl_laps.append(m["lap_ratio"])
            d_vis.append(m["shadow_visibility_mean"] - b["shadow_visibility_mean"])
            d_umbra.append((m["shadow_umbra_fraction_lt_0_20"] - b["shadow_umbra_fraction_lt_0_20"]) * 100.0)
        lines.append(
            f"| {case.label} | `{np.mean(dy_shares):+.1f}%` | `{np.mean(lap_shares):+.1f}%` | "
            f"`{np.mean(base_dys):+.3f}`→`{np.mean(abl_dys):+.3f}` | `{np.mean(abl_laps):.3f}` | "
            f"`{np.mean(d_vis):+.3f}` | `{np.mean(d_umbra):+.1f}pp` |"
        )

    report = "\n".join(lines) + "\n"
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(report, encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-factor ablation study (v3).")
    parser.add_argument("--preset", choices=("baseline", "phase2", "phase3", "phase4"), default="baseline")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    default_name = {
        "phase2": "ablation_phase2.md",
        "phase3": "ablation_phase3.md",
        "phase4": "ablation_phase4.md",
    }.get(args.preset, "ablation.md")
    out_path = args.out or (ROOT / "benchmarks" / default_name)
    report = run_ablation(ROOT / "outputs", out_path, preset=args.preset)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
