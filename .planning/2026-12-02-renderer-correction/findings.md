# Findings & Decisions

## Requirements
-

## Research Findings
- The fixed rig reproduced the archived PNG byte-for-byte at the decoded pixel level. Replacement ratios suppress red-free channels and remove the original light from areas in virtual shadow.
- Camera axes and provided normal orientation agree with the portrait geometry. Lower face red irradiance exceeds forehead even before composition. Bright background shadow visibility averages 0.019, compared with 1.0 for unoccluded rays. Neither preview nor half-resolution shadow mode was active.
- Depth-blocker interpolation can invent a depth at a visible cliff. The PCSS guide leaks about 4.1% of visibility across an ideal 2:1 depth cliff.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Use added-only radiance and source-anchored display compression for additive mode | Preserve original channels, exposure and texture with identity wherever virtual radiance is zero |
| Keep replacement as an explicit ratio/intrinsic/forward operation | Preserve existing callers and enable bounded source-light edits |
| Add confidence-aware shadow sampling and a convex depth-gated penumbra | Prevent invented blockers and cross-surface visibility |

## Issues Encountered
| Issue | Resolution |
|-------|------------|

## Resources
-
