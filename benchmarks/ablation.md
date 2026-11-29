# Phase 1 Single-Factor Ablation Report (v3)

Evaluated across **10 real human scenes** (`studio_3d()`, `skin_fidelity.enabled=False` to isolate base mechanisms).

## Baseline Error to Attribute

| Scene (Skin ROI) | Split | `orig_y` | `relit_y` | Brightness Gain (`ΔY`) | `lap_ratio` | `lap_rms` Inflation | `vis_mean` | `umbra<0.20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pinstripe_two_lights_mps` | `tuning` | `0.449` | `0.563` | `+0.114` | `1.160` | `+16.0%` | `0.500` | `26.0%` |
| `portrait_red_point_mps` | `tuning` | `0.455` | `0.570` | `+0.115` | `1.147` | `+14.7%` | `0.453` | `43.1%` |
| `watch_point_mps` | `tuning` | `0.364` | `0.473` | `+0.109` | `1.433` | `+43.3%` | `0.650` | `8.8%` |
| `human_pale_closeup_mps` | `tuning` | `0.437` | `0.504` | `+0.067` | `1.225` | `+22.5%` | `0.643` | `19.6%` |
| `human_studio_bangs_mps` | `tuning` | `0.476` | `0.517` | `+0.041` | `1.137` | `+13.7%` | `0.534` | `32.4%` |
| `human_white_bg_jacket_mps` | `tuning` | `0.484` | `0.620` | `+0.135` | `1.297` | `+29.7%` | `0.774` | `11.0%` |
| `human_sweater_hands_mps` | `held_out` | `0.424` | `0.515` | `+0.091` | `1.270` | `+27.0%` | `0.702` | `16.9%` |
| `human_moody_side_mps` | `held_out` | `0.575` | `0.584` | `+0.009` | `1.074` | `+7.4%` | `0.745` | `17.5%` |
| `human_bare_shoulder_mps` | `held_out` | `0.466` | `0.606` | `+0.141` | `1.302` | `+30.2%` | `0.410` | `52.7%` |
| `human_olive_profile_warm_mps` | `held_out` | `0.421` | `0.453` | `+0.032` | `1.051` | `+5.1%` | `0.732` | `14.9%` |

## Single-Factor Ablation Attribution

Shares are `(baseline_err - ablated_err) / baseline_err` across scenes with positive baseline error (positive = mechanism contributes to error; negative = mechanism suppresses error). `Δvis_mean` and `Δumbra` report `ablated - baseline`.

| Mechanism Ablated | Mean ΔY Share (%) | Mean `lap_rms` Inflation Share (%) | Mean ΔY (`base`→`abl`) | Mean `lap_ratio` | `Δvis_mean` | `Δumbra<0.20` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. `eff_sd` source floor (`RELIGHT_ABLATE_EFF_SD_FLOOR=1`) | `+3.9%` | `+6.3%` | `+0.085`→`+0.082` | `1.196` | `+0.000` | `+0.0pp` |
| 1b. Disable `source_shading` blend & SH fit (`blend=0`, `auto_sh=False`) | `-28.1%` | `-5.5%` | `+0.085`→`+0.100` | `1.186` | `+0.000` | `+0.0pp` |
| 2. Disable subsurface wrap (`RELIGHT_ABLATE_NO_SSS_WRAP=1`) | `+0.1%` | `+0.0%` | `+0.085`→`+0.085` | `1.210` | `+0.000` | `+0.0pp` |
| 3. Disable `compute_indirect_bounce` (`indirect_bounce_strength=0`) | `+21.1%` | `+15.4%` | `+0.085`→`+0.069` | `1.191` | `+0.000` | `+0.0pp` |
| 4. Disable `preserve_fill_balance` ambient (`preserve_fill_balance=0`) | `-16.0%` | `-14.8%` | `+0.085`→`+0.098` | `1.229` | `+0.000` | `+0.0pp` |
| 5. Decouple multiplicative texture scaling (`RELIGHT_ABLATE_ADDITIVE_TEXTURE=1`) | `-2.5%` | `+26.0%` | `+0.085`→`+0.088` | `1.141` | `+0.000` | `+0.0pp` |
| 5b. Disable wavelet detail lock (`detail_preservation_mode='baseline'`) | `+2.5%` | `+76.4%` | `+0.085`→`+0.084` | `1.120` | `+0.000` | `+0.0pp` |
| 6a. Disable residual glare separation (`RELIGHT_ABLATE_NO_GLARE_SEP=1`) | `+2.0%` | `+1.7%` | `+0.085`→`+0.085` | `1.211` | `+0.000` | `+0.0pp` |
| 6b. Disable perceptual color anchor (`RELIGHT_ABLATE_NO_CHROMA_ANCHOR=1`) | `+29.4%` | `+22.9%` | `+0.085`→`+0.065` | `1.177` | `+0.000` | `+0.0pp` |
| 7. Disable shadow floors (`fg_self_floor`, `org_floor`, `sil_floor`) | `+7.7%` | `+7.3%` | `+0.085`→`+0.080` | `1.196` | `-0.180` | `+24.8pp` |
| 8. Disable `micro_normal_bump` (`micro_normal_bump=0.0`) | `-0.0%` | `-0.0%` | `+0.085`→`+0.085` | `1.210` | `+0.000` | `-0.0pp` |
