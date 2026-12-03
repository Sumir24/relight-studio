# Backend upgrade progress

## Baseline — 2026-12-01

- Verified branch `fix/depth-render-consistency` and the intended Relight Studio remote, `original`. Preserved the existing untracked nested `AGENTS.md`.
- Existing `.venv` uses Python 3.14.6. Baseline suite: 265 passed, one Starlette deprecation warning.
- Re-rendered the cached portrait scene with `outputs/portrait_lighting.json` before changing the renderer. Baseline image and report are in `outputs/backend_upgrade_baseline/`. This run reused saved geometry and did not execute model inference.

## Shared rendering and geometry

- The deterministic render and session paths bypass legacy category-driven skin/material/skirt options. Kept stored settings readable. Far-field weighting now uses valid, saturated relative depth and low confidence. Sharp depth steps and invalid geometry are protected from interpolation, including shadow sampling at holes.
- Integrated pinned MoGe-2 Large and Small, estimated camera intrinsics, metric depth, direct normals and validity output. DA2 remains selectable and can serve as a fallback when explicit FOV and polarity are supplied.
- Dedicated `.venv-models312` uses Python 3.12.12, Torch 2.9.1 and Transformers 4.57.6. Preserved `.venv`. Installed the pinned MoGe v2 module and utility separately from upstream v3 CUDA dependencies. Checkpoint sizes: Large 1,323,815,904 bytes, Small 140,550,416 bytes.
- Real CPU inference succeeded for MoGe-2 Small and DA2 on the portrait, and MoGe-2 Large plus Florence-2, Grounding DINO and SAM2 on the architectural test image. DA2 also ran on that image. Small portrait geometry stage measured 11.10 s CPU and 7.89 s MPS across separate smoke runs. Large architecture geometry stage measured 23.60 s CPU.
- MoGe point/depth reprojection relative error was below 1.4e-7 in these runs. On the same portrait, maximum CPU/MPS difference was 1.29e-5 metres for depth and 1.84e-5 per normal component. These are alignment and runtime checks, not ground-truth reconstruction accuracy.

## Confidence, appearance and API

- Added geometry validity, source confidence and bounded relightability diagnostics. The quality report includes the raw confidence product for comparison. Combination thresholds remain heuristic.
- Retained SH fitting, excluded clipped and strongly metallic pixels, added an ambient-only result for underconstrained fits, and allowed a distinct secondary lobe. Unreliable model intrinsics fall back to ratio compositing in auto mode.
- Ran the optional ViTMatte and SigLIP stages on a real portrait. Matting changed 24,443 mask pixels at a 1e-5 threshold. SigLIP exported seven continuous material-family maps and uncertainty. The scores are descriptive evidence. No measured BRDF or refraction is inferred.
- Added ring, hemisphere and rim lights, with synthetic transport tests. IC-Light remains explicit opt-in.
- FastAPI upload, real CPU model subprocess, confidence-map discovery, relight and downloadable PNG passed end to end in 21.06 s. Result under `outputs/api-zoyqywwu/`. Added same-scene analysis reuse for identical input/configuration and exposed optional modelling and quality artifact fields.

## Benchmark and performance evidence

- Verified checksums for 46 locked photos: 16 reused local scenes and 30 CC-BY paired MIT/Adobe test scenes. Case coverage is strongest in interiors and portraits. Vehicles, animals and broader glass/food coverage still need dedicated examples and scored runs.
- Inspected the [portrait comparison](outputs/backend_upgrade_baseline/portrait_comparison.png). Both models produced actual relights. The image shows a pronounced silhouette shadow with MoGe and background shading artifacts with DA2. This sample alone does not establish a model-wide quality advantage.
- Saved [optional-model comparison](outputs/backend_upgrade_appearance/comparison.png) and [MIT paired visual check](outputs/backend_upgrade_mit/comparison.png). The MIT render uses a demonstration rig without calibrated reference lighting, so it is qualitative.
- Rendered a controlled 384×384 Blender source/target pair, EXR depth/normal passes, and registered numeric geometry. The [comparison](outputs/backend_upgrade_blender/comparison.png) showed strong darkening and a retained source shadow. With approximate engine power calibration, mean RGB error to the reference was 0.311 vs 0.112 for the unedited original. Decoded source no-op identity was exact.
- Profiled warm final rendering on the M5 with 16 GiB RAM. At 286×512 the CPU median was 0.396 s over five runs, with a 218 MB process peak RSS. At 572×1024 the CPU median was 1.608 s over three runs, with a 503 MB process peak RSS. Shadow marching and composition dominate the profile. Swapped the guided filter's Gaussian passes to an equivalent separable OpenCV path. Torch renderer acceleration is pending.
- Full Python 3.12 suite: 269 passed, one Starlette deprecation warning. Updated CUDA image and model install configuration. CUDA/Docker execution remains unverified on this host.

## Next implementation work

- Use the controlled Blender pair to validate shadow removal and source/target exposure calibration, then score more paired photos and fill the non-human coverage gaps.
- Profile a Torch shadow marcher against the existing implementation for parity and speed. Repeat at full resolution and on CUDA before treating the backend as production-ready.

## Additive renderer correction — 2026-12-02

- Replayed the archived front/below red render from the cached 371×552 MoGe-2 portrait. Decoded output matched the previous PNG exactly. That rig used replacement, and the existing add option also routed combined lighting through replacement ratios, exposure and tone mapping. The saved source key pointed away from the visible face and the raw source fit returned ambient alone. The target's raw diffuse was already stronger on the lower face (1.825 red versus 0.646 on the forehead), while the existing photograph had a brighter forehead. Shadow-on/off ablation isolated the rectangular background transitions to the screen-space visibility path. Bright-background mean visibility was 0.019 with the original occlusion pass. No preview resize or half-resolution shadow path was in use for this portrait.
- Added separate linear additive composition in `composite.py` and `engine.py`: preserve original radiance, add reflected virtual-only diffuse and GGX specular, apply soft mask and reliability once, apply exposure to the increment, and apply a source-anchored highlight shoulder. Without trusted intrinsic albedo, use the photograph as a bounded reflectance proxy. Existing replacement remains an explicit operation and keeps its calibrated ratio path. The benchmark rig now specifies `operation: add`.
- Updated `shadows.py`, `lighting.py`, `preview.py` and `geometry.py` so shadow taps use observed depth at cliffs, weak blocker confidence reduces occlusion, the default finite-radius pass uses four emitter samples, and previews drop contributions where no matching depth supports the receiver. On synthetic depth layers the previous penumbra leaked up to 0.041 in visibility across the cliff, versus zero with the new filter. Depth-derived boundary support is used when supplied normals lack an independent confidence map.
- Fixed-rig comparison, diagnostic maps, raw linear maps, crops, fixed settings and measurements are in [outputs/renderer_correction](outputs/renderer_correction). The same 8-bit sRGB masks give face mean RGB (0.682, 0.078, 0.082) → (0.533, 0.378, 0.379), green below 0.05 on 53.4% → 1.5% of face pixels, and full-frame clipped-pixel fraction 5.71% → 1.85% (original 1.85%). Bright-background mean RGB (0.242, 0.219, 0.219) → (0.957, 0.945, 0.945). Background same-surface red edit jump p99 0.082 → 0.016 and silhouette red p99 0.957 → 0.639. In dark jacket material above the noise cutoff, zero red dropped from 1.70% to 0.00% and red-gradient correlation rose from 0.858 to 0.971. No corrected channel fell below its source value.
- Ran 30 equal-distance red and white point-light comparisons at three intensities and five positions. All tested increments were monotonic and finite. At medium red the lower-face mean linear luminance gain was 0.0201 from below and 0.0107 from above. Decoded zero-light identity was exact. Two cached non-human photographs also passed identity and monotonic preservation checks against their source, with visible effects on the architectural scene and MIT interior.
- Ran all 281 tests in Python 3.12 with one pre-existing Starlette warning. The same-photo benchmark uses cached analysis only. Material confidence was unavailable for this portrait and the confidence PNG is a marked zero placeholder. The original overhead light remains visible. The single-image reflectance proxy and screen-space shadows limit how closely the result can match a physical reshoot, particularly in regions that were dark in the original or whose occluders are out of frame.

## Virtual fixture reflectance — 2026-12-03

The additive compositor now uses bounded inversion when only a source-shading map is supplied. For detected faces without usable intrinsics it estimates broad illumination within each face matte and preserves the finer luminance and chromatic detail. This is a heuristic for facial materials. Other surfaces without intrinsic maps still use the photographic proxy. Diagnostics expose the actual linear reflectance used for the fixture.

With identical geometry and the archived front/below fixture, mean diffuse red added on the forehead fell from 0.2433 to 0.0728. On the lower face it rose from 0.0820 to 0.1426. The engine replay and 30-position/intensity/color sweep are in [outputs/fixture_reflectance](outputs/fixture_reflectance). A synthetic plane with known reflectance and varying original illumination reproduces the analytical fixture-on image. All 283 tests passed. A matched real fixture-on capture is still needed to assess physical accuracy.

## Detached directional shadows — 2026-12-03

Replayed the archived MoGe Small and Depth Anything V2 portrait in source-to-target mode with the saved portrait rig. Independent source-shadow and target-shadow ablations exposed competing wedges on the wall. A camera-depth comparison alone treated the unobserved space behind every foreground pixel as an occluder. For model-estimated geometry the directional ray march now fades intersections beyond a bounded depth band. Explicit thickness controls remain available. The relative-depth replacement compositor now carries geometry confidence through to the final edit strength. This also reduces the visibility of noisy depth-derived wall normals in the DA2 fallback.

The analytic regression projects a detached blocker's shadow 15 pixels to either side and verifies open wall between it and the silhouette in both marchers. On the cached portrait the 99th percentile horizontal red edit jump on the left wall fell from 6 to 2 code values for MoGe and 11 to 2 for DA2. See [comparison and ablations](outputs/head_shadow_review). All 284 tests passed. The thickness band is an uncertainty heuristic. No paired physical exposure is available for the pictured portrait.
