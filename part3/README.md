# Part 3: metric scale calibration

Part 3 follows one direction of the course handout, **metric scale calibration** (Direction B),
from a single global factor to a per-image, evidence-based factor.

| Folder | Role in the report | Status |
| --- | --- | --- |
| [`coscale/`](coscale/) | **Main method, CoScale** (Sec. 4–5): cross-model consensus scale for Depth Pro 2-H+ | frozen, evaluated on NYU, KITTI, ETH3D, DIODE, Sintel |
| [`metric_scale_calibration/`](metric_scale_calibration/), [`round2_calibration_refinement/`](round2_calibration_refinement/) | Starting point (Table 2): one development-fitted factor, then scale + shift + guided filter, on UniDepthV2-S | NYU −6.96% / −8.88% AbsRel; see [`GLOBAL_SCALE.md`](GLOBAL_SCALE.md) and [`PLAN.md`](PLAN.md) |
| [`geoanchor/`](geoanchor/) | Analysis "Is correcting the focal length enough?" (Sec. 5.6, supplement C) | complete, three stages |
| `structfocal/`, `geoanchor_checks/`, `focal_gap/`, `feasibility/` | Focal-length research that led to GeoAnchor | exploration |
| `improve_a/`, `improve_b/`, `multiclip/`, `common.py` | Temporal post-processing of relative video depth (supplement E) | exploration; stabler, not more accurate |
| [`notes/`](notes/) | Planning notes, SOTA survey, candidate study, research index (Chinese) | records |

The global-scale scripts and several exploration scripts verify their own SHA-256 or import
siblings by relative path, so they keep their original file names and locations.

## Exploration experiment names

The focal-length exploration used experiment numbers that are unrelated to CoScale:

| Name | Folder | Content |
| --- | --- | --- |
| StructFocal E0 | `structfocal/e0_*` | structural focal votes on Depth Pro 2's own inverse depth |
| E1 | `structfocal/e1_*` | synthetic and ground-truth controls of the plane-based focal estimate |
| E2 (R0) | `structfocal/e2_gate.py` | structural estimate with a one-sided gate (r ≥ 1.15) |
| E4 | `structfocal/e4_*` | SR-RAW optical zoom |
| E5 FocalUnshrink | `structfocal/e5_*` | baseline that only rescales the predicted focal |
| E6 ZoomAnchor | `structfocal/e6_zoomanchor.py` | registration-based relative zoom with a wide-frame anchor |
| E7 | `notes/structfocal-plan.md` §21 | NYU standard protocol check |
| checks 1–7 | `geoanchor_checks/` | risk checks before GeoAnchor (focal response, registration, votes, vanishing points) |
| improvement A / B | `improve_a/`, `improve_b/` | flicker field for DA V2-S / re-stitching of VDA-S windows |
