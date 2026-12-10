# GeoAnchor: focal-only correction for Depth Pro 2 (report Sec. 5.6 and supplement C)

GeoAnchor answers one question of the report: **is correcting the focal length enough to fix metric
depth?** Depth Pro 2 (H) stays frozen and only its focal length is changed, using geometry that
needs no training: frame-to-frame registration of zoom sequences and a fine-tuned focal head as a
gated candidate.

Answer: correcting the focal length helps a lot when the camera is misjudged (digital zoom:
AbsRel −42% at 1.5×, −48% at 2×; zoom videos: focal error 35.0% → 9.8%), but even the true focal
length does not fix depth when the inverse-depth bias *k* dominates (constant 1.5× crops
0.228 → 0.350, InFlux++ nature 0.799 → 1.265). This is why CoScale also uses a depth cue.

## Method (GeoAnchor-U, `geoanchor/unified.py`)

| Input | Rule |
| --- | --- |
| single image (S) | output is bitwise identical to Depth Pro 2 single-image mode |
| video clip (V) | one focal length per clip; adopt the fine-tuned focal head (FT2) only if it is ≥ 15% larger than Depth Pro 2's video-mode focal |
| declared zoom sequence (Z) | register frames (SIFT + RANSAC similarity), solve relative log zoom by least squares on the frame graph, anchor on the widest frame, and adopt the propagated focal only on frames where it is ≥ 15% larger than Depth Pro 2's |

The one-sided gate follows from the observation that both Depth Pro 2 and FT2 fail by
under-estimating the focal length. Depth = f / (W · inverse depth) with the video-mode inverse depth.

## Stages (each fixed in writing before its test data were scored)

| Stage | Files | Outcome |
| --- | --- | --- |
| 1, 1b – learned focal module | `docs/PREREG_stage1*.md`, `docs/RESULTS_stage1*.md`, `train.py`, `geoanchor/models.py` | no gain over a training-free structural estimate (0.246 / 0.167 vs. 0.165 AbsRel); single-camera training learned that camera's field of view |
| 2 – zoom sequences (Mode Z) | `docs/PREREG_stage2.md`, `docs/RESULTS_stage2.md`, `train_z.py`, `run_eval_z.py`, `run_eval_srraw.py` | ARKit zoom AbsRel −39.9%; fails on real optical zoom (SR-RAW focal error 48.9% vs. 9.3%) because the FT2 anchor collapses at long focal lengths |
| 3 – unified rules (GeoAnchor-U) | `docs/UNIFIED_PLAN.md`, `docs/PREREG_stage3.md`, `docs/RESULTS_stage3.md`, `run_eval_u.py` | passes digital zoom (U4) and narrow-FoV optical zoom (U6); fails no-harm on normal ARKit clips by 0.002 AbsRel (U2), synthetic-zoom depth (U5) and the temporal criterion by 0.0005 (U3) |

Stage reports are in Chinese; the tables and verdicts are summarised above and in the report.

## Code layout

| Path | Content |
| --- | --- |
| `geoanchor/` | `unified.py` (GeoAnchor-U rules), `graph_z.py` and `lsq.py` (zoom graph least squares), `models.py`, `losses*.py`, `features.py`, `fallback.py` (learned stages) |
| `geo/` | registration, structural focal votes, vanishing points; `_legacy.py` puts `research/structfocal` and `research/geoanchor_checks` on the import path |
| `data/` | dataset fetchers and manifest builders (ARKitScenes, SUN RGB-D, SR-RAW, InFlux++, zoom generator) |
| `precompute/` | Depth Pro 2 inference and feature stores (GPU) |
| `baselines/ft_focal_head.py` | fine-tuned focal head (FT2) |
| `run_eval*.py`, `calibrate*.py`, `train*.py` | evaluation, dev-only calibration, training |
| `scripts/` | server pipelines (`pipeline*.sh`), summaries |
| `tests/` | `test_core.py`, `test_mode_z.py`, `test_unified.py` (CPU), `check_geo_regression.py` (needs caches) |
| `configs/` | stage-1 configs and ablations |
| `docs/` | design plans, pre-registrations and stage results (Chinese); `README_zh.md` is the original server README |
| `research/` | frozen precursor scripts that GeoAnchor imports or that produce numbers in the report; usage lines inside them refer to the original layout `part3/<name>/`. One-off diagnostics are in tag `archive/GeoAnchor` |

`research/` holds the work that GeoAnchor builds on:

| Folder | Content | Used in the report |
| --- | --- | --- |
| `research/feasibility/nyu_scale_decomposition.py` | per-image scale error vs. AbsRel of UniDepthV2-S on NYU | Sec. 3.4 (correlation 0.845) |
| `research/focal_gap/` | Depth Pro 2 with predicted vs. true focal length on Bonn; video focal consensus | Sec. 3.4 (AbsRel 0.298 → 0.102) |
| `research/structfocal/` | StructFocal: structural focal votes (`structfocal.py`, `e0_*`, `e1_*`), ZoomAnchor (`e6_zoomanchor.py`), NYU single-image check (`e7_nyu.py`) | imported by GeoAnchor (baselines R0 and E6) |
| `research/geoanchor_checks/` | vanishing-point focal votes (`check4_vanishing.py`) and the pre-registration of the risk checks | imported by GeoAnchor (`geo/vanishing.py`) |

## Running

The pipelines ran on a GPU server; `paths.py` puts all artefacts under `GA_ROOT`
(default `/data/disk1/scratch/jzhao469/geoanchor`; override with `export GA_ROOT=...`).
The shell pipelines expect the repository checked out as `code/` next to a Python env `env/`.

```bash
export GA_ROOT=/path/to/workdir
python part3/geoanchor/tests/test_unified.py          # CPU unit tests of the unified rules
bash part3/geoanchor/scripts/pipeline_z.sh            # Mode Z: inference -> features -> store -> eval (GPU)
python part3/geoanchor/run_eval_u.py --help           # GeoAnchor-U evaluation from cached predictions
```

Result tables: `part3/geoanchor/results/` (stage 1–2), `part3/geoanchor/results/unified/`
(stage 3: `final3_test.json`, `*_test.log`), and `part3/geoanchor/results/diagnosis/` for Sec. 3.4.
