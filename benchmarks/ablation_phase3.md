# Phase 1 Single-Factor Ablation Report (v3)

Evaluated across **10 real human scenes** (`studio_3d()`, `skin_fidelity.enabled=False` to isolate base mechanisms).

## Baseline Error to Attribute

| Scene (Skin ROI) | Split | `orig_y` | `relit_y` | Brightness Gain (`ΔY`) | `lap_ratio` | `lap_rms` Inflation | `vis_mean` | `umbra<0.20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pinstripe_two_lights_mps` | `tuning` | `0.449` | `0.567` | `+0.118` | `1.149` | `+14.9%` | `0.472` | `24.9%` |
| `portrait_red_point_mps` | `tuning` | `0.455` | `0.475` | `+0.020` | `1.015` | `+1.5%` | `0.425` | `34.0%` |
| `watch_point_mps` | `tuning` | `0.364` | `0.332` | `-0.032` | `1.149` | `+14.9%` | `0.569` | `15.9%` |
| `human_pale_closeup_mps` | `tuning` | `0.437` | `0.524` | `+0.087` | `1.253` | `+25.3%` | `0.517` | `19.3%` |
| `human_studio_bangs_mps` | `tuning` | `0.476` | `0.512` | `+0.036` | `1.136` | `+13.6%` | `0.465` | `27.3%` |
| `human_white_bg_jacket_mps` | `tuning` | `0.484` | `0.536` | `+0.052` | `1.143` | `+14.3%` | `0.678` | `12.0%` |
| `human_sweater_hands_mps` | `held_out` | `0.424` | `0.430` | `+0.006` | `1.072` | `+7.2%` | `0.656` | `16.7%` |
| `human_moody_side_mps` | `held_out` | `0.575` | `0.571` | `-0.003` | `1.055` | `+5.5%` | `0.730` | `16.4%` |
| `human_bare_shoulder_mps` | `held_out` | `0.466` | `0.529` | `+0.063` | `1.212` | `+21.2%` | `0.352` | `52.9%` |
| `human_olive_profile_warm_mps` | `held_out` | `0.421` | `0.450` | `+0.029` | `1.055` | `+5.5%` | `0.663` | `15.2%` |

## Single-Factor Ablation Attribution

Shares are `(baseline_err - ablated_err) / baseline_err` across scenes with positive baseline error (positive = mechanism contributes to error; negative = mechanism suppresses error). `Δvis_mean` and `Δumbra` report `ablated - baseline`.

| Mechanism Ablated | Mean ΔY Share (%) | Mean `lap_rms` Inflation Share (%) | Mean ΔY (`base`→`abl`) | Mean `lap_ratio` | `Δvis_mean` | `Δumbra<0.20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `eff_sd` source floor (`RELIGHT_ABLATE_EFF_SD_FLOOR=1`) | `+2.1%` | `+9.5%` | `+0.038`→`+0.035` | `1.112` | `+0.000` | `+0.0pp` |
| 1b. Disable `source_shading` blend & SH fit (`blend=0`, `auto_sh=False`) | `-42.3%` | `-51.1%` | `+0.038`→`+0.056` | `1.110` | `+0.000` | `+0.0pp` |
| 2. Disable subsurface wrap (`RELIGHT_ABLATE_NO_SSS_WRAP=1`) | `+0.1%` | `+0.4%` | `+0.038`→`+0.038` | `1.124` | `+0.000` | `+0.0pp` |
| 3. Disable `compute_indirect_bounce` (`indirect_bounce_strength=0`) | `+0.3%` | `+0.9%` | `+0.038`→`+0.037` | `1.123` | `+0.000` | `+0.0pp` |
| 4. Disable `preserve_fill_balance` ambient (`preserve_fill_balance=0`) | `-22.6%` | `-25.6%` | `+0.038`→`+0.046` | `1.140` | `+0.000` | `+0.0pp` |
| 5. Decouple multiplicative texture scaling (`RELIGHT_ABLATE_ADDITIVE_TEXTURE=1`) | `-0.3%` | `-51.7%` | `+0.038`→`+0.039` | `1.120` | `+0.000` | `+0.0pp` |
| 5b. Disable wavelet detail lock (`detail_preservation_mode='baseline'`) | `+2.6%` | `+142.1%` | `+0.038`→`+0.036` | `1.030` | `+0.000` | `+0.0pp` |
| 6a. Disable residual glare separation (`RELIGHT_ABLATE_NO_GLARE_SEP=1`) | `+1.4%` | `+11.1%` | `+0.038`→`+0.035` | `1.114` | `+0.000` | `+0.0pp` |
| 6b. Disable perceptual color anchor (`RELIGHT_ABLATE_NO_CHROMA_ANCHOR=1`) | `+48.7%` | `+61.1%` | `+0.038`→`+0.010` | `1.081` | `+0.000` | `+0.0pp` |
| 7. Disable shadow floors (`fg_self_floor`, `org_floor`, `sil_floor`) | `+2.6%` | `+3.0%` | `+0.038`→`+0.036` | `1.119` | `-0.091` | `+22.5pp` |
| 8. Disable `micro_normal_bump` (`micro_normal_bump=0.0`) | `+0.0%` | `+0.0%` | `+0.038`→`+0.038` | `1.124` | `+0.000` | `+0.0pp` |
