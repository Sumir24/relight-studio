# AGENTS.md — Relight Studio Engineering Instructions

## 1. Project mission

Relight Studio is a general-purpose, single-image spatial relighting engine.

The user imports a photograph, positions virtual lights within an estimated scene and receives a realistically relit version of the original photograph.

The original photograph is the authoritative visual source. Estimated geometry, segmentation, materials and illumination exist exclusively to guide lighting.

Prioritize:

1. Original-image preservation.
2. Physically plausible lighting.
3. Generalization across photographic subjects.
4. Reliable uncertainty handling.
5. Measurable visual quality.
6. Runtime performance.
7. Maintainable architecture.

## 2. Development scope

Current development is backend-only.

Allowed:

- Model integration and inference.
- Dependency installation and model downloads.
- Geometry, depth and normal estimation.
- Camera calibration.
- Segmentation and matting.
- Material estimation.
- Intrinsic decomposition.
- Source illumination estimation.
- Physical rendering.
- Confidence estimation.
- Backend APIs and workers.
- GPU acceleration.
- Testing, benchmarking and diagnostics.

Do not implement frontend features, UI redesigns, browser previews or unrelated application functionality unless explicitly requested.

## 3. Repository safety

Repository: `Sumir24/relight-studio`

Target branch: `fix/depth-render-consistency`

Expected local project directory:

`~/Codes/studio/relight_studio_core`

The repository may have multiple remotes, including `origin` and `original`.

Before editing:

- Verify the repository root.
- Verify the active branch.
- Inspect working-tree changes.
- Preserve existing user modifications.
- Verify the intended remote without changing it.

Never:

- Force-push.
- Reset or discard user changes.
- Delete branches.
- Change Git remotes.
- Modify unrelated repositories.
- Push or publish changes without authorization.
- Expose credentials, tokens or private configuration.

Keep implementation changes small, reviewable and reversible.

## 4. Approved model architecture

| Responsibility | Approved technology |
|---|---|
| Primary geometry | MoGe-2 ViT-L Normal |
| Fast geometry | MoGe-2 ViT-S |
| Depth fallback | Depth Anything V2 Small |
| Camera estimation | MoGe-2, reliable EXIF or explicit calibration |
| Discovery | Florence-2 |
| Grounding | Grounding DINO |
| Segmentation | SAM2 |
| Soft matting | BiRefNet or ViTMatte |
| Material scoring | SigLIP or CLIP |
| Intrinsic prior | Optional Marigold IID |
| Source illumination | Spherical harmonics and intrinsic-independent fallback |
| Physical rendering | Deterministic Lambertian/GGX-based renderer |
| Neural enhancement | Optional IC-Light SD1.5, disabled by default |
| GPU computation | PyTorch MPS/CUDA |
| Runtime | Python 3.12 model environment |
| Architecture | Separate API and model-worker processes |

Verify exact checkpoint identifiers, licenses, supported outputs and dependency compatibility.

Do not introduce alternative models merely because they are newer. Model replacement requires evidence of a measurable improvement or a documented compatibility issue.

Research-only and non-commercial models must remain isolated from the commercially deployable default pipeline.

## 5. Architectural principles

Maintain clear interfaces between:

- Image ingestion.
- Camera estimation.
- Geometry providers.
- Scene analysis.
- Segmentation and matting.
- Material estimation.
- Source-light estimation.
- Confidence estimation.
- Physical rendering.
- Output composition.
- Model runtime.
- Benchmarking.

Preserve existing abstractions when they are suitable.

Scene analysis should execute once per image and be reusable across multiple lighting edits.

The renderer must not rerun expensive scene-analysis models whenever light parameters change.

Use versioned scene artifacts and cache keys that include relevant model, configuration and input-image identifiers.

## 6. Image preservation contract

Non-negotiable requirements:

- Preserve original image dimensions and pixel correspondence.
- Preserve composition, identity, geometry, silhouettes and textures.
- Preserve fine details and original photographic characteristics.
- Never regenerate the image as part of default relighting.
- Never use a rendered proxy mesh as the final photograph.
- Never silently replace original colours with predicted albedo.
- Never introduce invented objects, facial features or background content.
- Do not use image warping to compensate for inaccurate geometry.

When relighting is disabled, the decoded output pixel array must exactly match the original decoded input.

Lossless image export should preserve this equality.

Existing shadows, highlights and reflections must be handled conservatively when their underlying appearance cannot be recovered.

## 7. Geometry contract

All geometry providers must expose a consistent, documented representation of available:

- Depth.
- Camera-space point maps.
- Surface normals.
- Camera intrinsics or FOV.
- Validity masks.
- Geometry confidence.
- Coordinate conventions.
- Scale information.
- Provider metadata.

Requirements:

- No hardcoded 60-degree FOV.
- No silent depth inversion.
- No inconsistent coordinate systems.
- No uncontrolled depth normalization.
- No incorrect normal orientation.
- No invalid geometry participating in shadow calculations.
- No mesh bridging across foreground-background discontinuities.
- No invented hidden geometry treated as observed evidence.

Validate projection and unprojection consistency.

Use direct predicted normals and geometry-derived normals appropriately, with consistency checks.

Treat single-image metric geometry as an uncertain estimate.

## 8. Generalization contract

The rendering engine must not depend on object-category-specific lighting rules.

Prohibited:

- Label-to-material lookup tables.
- Hardcoded skin lighting.
- Sky detection based solely on colour or image position.
- Portrait-exclusive rendering assumptions.
- Semantic labels directly determining physical parameters.

Semantic models may assist segmentation, material scoring and uncertainty estimation.

Identical numerical scene buffers and light parameters must produce identical rendering regardless of semantic label names.

The engine must support diverse inputs, including portraits, products, vehicles, interiors, architecture, landscapes, animals, food, artwork and low-light photography.

## 9. Lighting contract

Support spatially meaningful:

- Directional lights.
- Point lights.
- Area lights.
- Spotlights.
- Rim lights.
- Hemisphere lights.
- Ring lights.

Use consistent definitions of:

- Light position.
- Direction.
- Intensity.
- Colour.
- Distance.
- Falloff.
- Source size.
- Shadow softness.
- Coordinate frame.
- Scene scale.

Perform physical calculations in linear colour space.

Use Lambertian diffuse and GGX specular approximations where appropriate.

Preserve stable lighting behaviour across different photographs while respecting estimated geometry and material differences.

Do not equate uniform controls with identical pixel changes across physically different scenes.

Prevent NaNs, infinities, negative invalid radiance, uncontrolled exposure changes and unnecessary clipping.

## 10. Uncertainty and confidence

Maintain separate per-pixel confidence channels for:

- Geometry.
- Materials.
- Source illumination.

Maintain explicit validity masks independently of confidence.

Build a unified relightability representation using calibrated confidence combination.

Evaluate multiplicative confidence against alternatives before finalizing the formulation.

Uncertainty should reduce unreliable lighting contributions without creating abrupt boundaries or suppressing all useful relighting.

Expose diagnostic confidence maps and a scene-quality summary.

Never present inferred geometry, materials or source lighting as known ground truth.

## 11. Intrinsic decomposition and neural models

Intrinsic decomposition is optional.

The deterministic renderer must remain functional when Marigold IID or another optional model is unavailable.

Predicted albedo, shading and material information are uncertain priors.

Do not overwrite the original photograph with intrinsic outputs.

IC-Light and other generative enhancement systems must remain isolated, optional and disabled by default.

They must never silently participate in the image-preserving rendering path.

## 12. Runtime environment

Primary local development hardware:

- Apple M5 MacBook Air.
- 16 GB unified memory.
- Apple Silicon MPS acceleration.

Requirements:

- Use a dedicated Python 3.12 virtual environment for the new model stack.
- Do not destroy the existing environment before validating its replacement.
- Never install dependencies globally.
- Pin compatible dependencies.
- Verify package availability before installation.
- Verify actual MPS operator compatibility.
- Provide CPU fallback where necessary.
- Retain CUDA compatibility where practical.
- Avoid keeping unnecessary large models resident simultaneously.
- Reuse cached model weights.
- Avoid duplicate model downloads.
- Document actual checkpoint sizes and memory requirements.
- Use lazy model initialization and controlled model unloading.

Do not assume a model runs on MPS merely because PyTorch detects MPS availability.

## 13. Performance

Correctness precedes optimization.

Measure separately:

- Cold model initialization.
- Scene analysis.
- Cached rendering.
- Output composition.
- Peak memory.
- End-to-end latency.

Profile before moving operations to GPU.

Optimize verified bottlenecks rather than rewriting the complete renderer.

Target sub-second cached final rendering at a documented image resolution and hardware configuration.

Report achieved performance and remaining bottlenecks honestly.

## 14. Testing and visual validation

Every significant implementation must include relevant tests.

Required coverage:

- Zero-light identity.
- Depth polarity.
- Projection and unprojection.
- Camera calibration.
- Normal orientation.
- Pixel alignment.
- Invalid geometry.
- Foreground-background boundaries.
- Label invariance.
- Confidence behaviour.
- Light direction.
- Distance falloff.
- Material uncertainty.
- Specular preservation.
- Numerical stability.
- CPU/MPS consistency where supported.
- Existing renderer regressions.

Use real photographs and synthetic ground truth.

Maintain a locked benchmark of at least 30 diverse photographs.

Retain original baseline outputs for comparisons.

Save actual:

- Original image.
- Depth map.
- Normal map.
- Validity mask.
- Confidence maps.
- Relit image.
- Difference map.
- Comparison board.

Evaluate numerical metrics together with visual outputs.

Passing unit tests alone does not establish photographic quality.

Never fabricate test results, model inference, performance measurements or visual evidence.

## 15. Licensing

Check licenses separately for:

- Source code.
- Model weights.
- Encoders and dependencies.
- Training or benchmark datasets.
- Downloaded photographic assets.

Do not assume that a repository license also covers its model weights.

Maintain a model and dataset license inventory.

Isolate research-only or non-commercial dependencies.

Flag unresolved licensing issues before enabling a model in the default production pipeline.

## 16. Execution behaviour

When given an implementation task:

1. Inspect only the relevant code and existing progress.
2. Identify the smallest effective implementation.
3. Make actual code changes.
4. Install or download required dependencies when authorized.
5. Execute relevant tests.
6. Run real inference where applicable.
7. Inspect actual output evidence.
8. Fix identified regressions.
9. Update PROGRESS.md.
10. Continue to the next approved task when possible.

Do not repeatedly produce architecture plans instead of implementing.

Do not rewrite working components unnecessarily.

Do not request approval for routine reversible engineering decisions.

Ask before destructive actions, consequential architecture deviations, unapproved external transfers or unresolved licensing decisions.

If blocked, record the exact blocker and continue independent tasks.

## 17. Token and usage efficiency

The user has a limited monthly Codex usage budget.

Maximize completed and verified engineering work per session.

- Read PROGRESS.md before repeating repository investigations.
- Search targeted files instead of repeatedly scanning the entire repository.
- Reuse existing code, tests, model caches and benchmark artifacts.
- Avoid excessive explanations and speculative research.
- Avoid unnecessary subagents and duplicate parallel investigations.
- Do not repeatedly reinstall functioning dependencies.
- Do not generate redundant documentation.
- Use concise terminal outputs.
- Run targeted tests during implementation and full regression suites at checkpoints.
- Preserve reproducible commands and results for future sessions.
- Do not sacrifice correctness or verification merely to reduce token usage.

## 18. Persistent development state

Maintain PROGRESS.md containing:

- Current development phase.
- Completed implementations.
- Relevant changed files.
- Installed model versions.
- Verified environment configuration.
- Actual test results.
- Benchmark output locations.
- Performance measurements.
- Known defects.
- Unresolved blockers.
- Next implementation task.

Update this file after every meaningful checkpoint.

Do not mark incomplete or unverified work as completed.

## 19. Reporting format

Keep checkpoint reports concise:

- Completed.
- Changed files.
- Tests and inference results.
- Visual and performance evidence.
- Remaining issues.
- Next task.

Distinguish implementation from validation.

Distinguish measured results from expectations.

Never claim production readiness solely because the code executes.

## 20. Definition of success

Relight Studio succeeds when a user can import a diverse real photograph, place virtual lights in an estimated spatial scene and obtain physically plausible lighting changes while retaining the original photograph's identity, structure, composition and detail.

Success is demonstrated through actual photographic outputs, controlled synthetic tests, regression testing and measured runtime performance.

The objective is not to integrate the largest number of AI models. The objective is to build the most reliable image-preserving relighting backend possible within the available computational resources.