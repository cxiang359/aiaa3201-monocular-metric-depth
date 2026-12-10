# Part 3: metric scale calibration

Part 3 follows one direction of the course handout, **metric scale calibration** (Direction B):
from one development-fitted factor to a per-image factor estimated from cross-model evidence.

| Folder | Role in the report |
| --- | --- |
| [`coscale/`](coscale/) | **Main method, CoScale** (Sec. 4–5): consensus scale for Depth Pro 2-H+, evaluated on NYU, KITTI, ETH3D, DIODE and Sintel |
| [`metric_scale_calibration/`](metric_scale_calibration/) | Starting point (Table 2): one factor fitted on the 795 NYU development images for UniDepthV2-S (AbsRel −6.96%) |
| [`round2_calibration_refinement/`](round2_calibration_refinement/) | Table 2: scale + shift + guided filter, chosen on a scene-split validation set (AbsRel −8.88%) |
| [`geoanchor/`](geoanchor/) | Analysis "Is correcting the focal length enough?" (Sec. 5.6, supplement C) and the scale diagnosis of Sec. 3.4 |

[`PLAN.md`](PLAN.md) and [`GLOBAL_SCALE.md`](GLOBAL_SCALE.md) belong to the two global-scale folders
(Chinese). `PLAN.md` stays here because the calibration scripts verify its SHA-256.

Earlier exploration that the report only mentions in passing (temporal post-processing of
relative video depth, the multi-clip study, the optical-flow expansion test, planning notes and
peer-review checks) is kept in tags `archive/part1b-2b` and `archive/GeoAnchor` and is not needed to reproduce the report.
