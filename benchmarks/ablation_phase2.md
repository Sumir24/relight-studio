# Phase 1 Single-Factor Ablation Report (v3)

Evaluated across **10 real human scenes** (`studio_3d()`, `skin_fidelity.enabled=False` to isolate base mechanisms).

## Baseline Error to Attribute

| Scene (Skin ROI) | Split | `orig_y` | `relit_y` | Brightness Gain (`ΔY`) | `lap_ratio` | `lap_rms` Inflation | `vis_mean` | `umbra<0.20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pinstripe_two_lights_mps` | `tuning` | `0.449` | `0.568` | `+0.119` | `1.153` | `+15.3%` | `0.523` | `25.3%` |
| `portrait_red_point_mps` | `tuning` | `0.455` | `0.473` | `+0.018` | `1.013` | `+1.3%` | `0.548` | `24.1%` |
| `watch_point_mps` | `tuning` | `0.364` | `0.337` | `-0.027` | `1.159` | `+15.9%` | `0.594` | `15.3%` |
| `human_pale_closeup_mps` | `tuning` | `0.437` | `0.527` | `+0.090` | `1.261` | `+26.1%` | `0.569` | `15.5%` |
| `human_studio_bangs_mps` | `tuning` | `0.476` | `0.517` | `+0.041` | `1.143` | `+14.3%` | `0.572` | `20.2%` |
| `human_white_bg_jacket_mps` | `tuning` | `0.484` | `0.536` | `+0.052` | `1.143` | `+14.3%` | `0.707` | `10.4%` |
| `human_sweater_hands_mps` | `held_out` | `0.424` | `0.429` | `+0.005` | `1.067` | `+6.7%` | `0.688` | `14.4%` |
| `human_moody_side_mps` | `held_out` | `0.575` | `0.575` | `+0.000` | `1.058` | `+5.8%` | `0.744` | `16.4%` |
| `human_bare_shoulder_mps` | `held_out` | `0.466` | `0.529` | `+0.063` | `1.211` | `+21.1%` | `0.395` | `48.9%` |
| `human_olive_profile_warm_mps` | `held_out` | `0.421` | `0.449` | `+0.028` | `1.053` | `+5.3%` | `0.672` | `14.6%` |

## Single-Factor Ablation Attribution

Shares are `(baseline_err - ablated_err) / baseline_err` across scenes with positive baseline error (positive = mechanism contributes to error; negative = mechanism suppresses error). `Δvis_mean` and `Δumbra` report `ablated - baseline`.

| Mechanism Ablated | Mean ΔY Share (%) | Mean `lap_rms` Inflation Share (%) | Mean ΔY (`base`→`abl`) | Mean `lap_ratio` | `Δvis_mean` | `Δumbra<0.20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `eff_sd` source floor (`RELIGHT_ABLATE_EFF_SD_FLOOR=1`) | `+1.6%` | `+9.7%` | `+0.039`→`+0.036` | `1.114` | `+0.000` | `+0.0pp` |
| 1b. Disable `source_shading` blend & SH fit (`blend=0`, `auto_sh=False`) | `-53.5%` | `-79.9%` | `+0.039`→`+0.060` | `1.118` | `+0.000` | `+0.0pp` |
| 2. Disable subsurface wrap (`RELIGHT_ABLATE_NO_SSS_WRAP=1`) | `+0.1%` | `+0.4%` | `+0.039`→`+0.039` | `1.126` | `+0.000` | `+0.0pp` |
| 3. Disable `compute_indirect_bounce` (`indirect_bounce_strength=0`) | `+0.6%` | `+1.2%` | `+0.039`→`+0.038` | `1.125` | `+0.000` | `+0.0pp` |
| 4. Disable `preserve_fill_balance` ambient (`preserve_fill_balance=0`) | `-23.8%` | `-30.1%` | `+0.039`→`+0.047` | `1.143` | `+0.000` | `+0.0pp` |
| 5. Decouple multiplicative texture scaling (`RELIGHT_ABLATE_ADDITIVE_TEXTURE=1`) | `-0.5%` | `-52.3%` | `+0.039`→`+0.040` | `1.117` | `+0.000` | `+0.0pp` |
| 5b. Disable wavelet detail lock (`detail_preservation_mode='baseline'`) | `+2.6%` | `+142.2%` | `+0.039`→`+0.037` | `1.037` | `+0.000` | `+0.0pp` |
| 6a. Disable residual glare separation (`RELIGHT_ABLATE_NO_GLARE_SEP=1`) | `+0.5%` | `+10.7%` | `+0.039`→`+0.036` | `1.118` | `+0.000` | `+0.0pp` |
| 6b. Disable perceptual color anchor (`RELIGHT_ABLATE_NO_CHROMA_ANCHOR=1`) | `+48.5%` | `+63.0%` | `+0.039`→`+0.012` | `1.084` | `+0.000` | `+0.0pp` |
| 7. Disable shadow floors (`fg_self_floor`, `org_floor`, `sil_floor`) | `+1.1%` | `+2.2%` | `+0.039`→`+0.038` | `1.123` | `-0.064` | `+15.8pp` |
| 8. Disable `micro_normal_bump` (`micro_normal_bump=0.0`) | `+0.0%` | `+0.0%` | `+0.039`→`+0.039` | `1.126` | `+0.000` | `+0.0pp` |
