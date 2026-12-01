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
