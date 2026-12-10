# CoScale: training-free cross-model consensus for metric scale

CoScale is the Part 3 method of the report. It calibrates the metric scale of
**Depth Pro 2-H+** (DP2-H+, single-image mode) on one RGB image, using two other frozen
models as evidence. No network is trained or fine-tuned, and no ground truth, EXIF,
intrinsics or neighbouring frames are used at inference.

```
RGB ─┬─ DP2-H+      → D_H, f_H ─┐
     ├─ MA-Student  → D_S, f_S ─┼─ Consensus Scale (CS) → s·D_H → validity selection (VS) → hole filling (HF) → depth (m)
     └─ MoGe-2-L    → D_M ──────┘
```

1. **Consensus Scale (CS)** – `coscale/consensus_scale.py`
   * focal cue `s_f = f_S / f_H` (depth is proportional to the focal length the network assumes);
   * depth cue `s_d = exp(median(log D_M − log D_H))` on jointly valid, locally smooth pixels, with
     coverage `c ≥ 0.25`, spread `m ≤ 0.25` and 4×4-cell agreement `g ≤ 0.30`;
   * `s = exp(Σ w_i log s_i / (α + Σ w_i))` with `w_f = 0.5`, `w_d = 0.5·c/(1+m+g)`, `α = 0.35`
     (pseudo-weight on "no correction", so `s` always shrinks toward 1);
   * fallback `s = 1` if no cue is reliable or the cues disagree by more than `e^0.5 ≈ 1.65×`.
2. **Validity selection (VS)** – `coscale/invalid_pixels.py`: switch the whole image to MA-Student only
   if it has strictly fewer invalid pixels than `s·D_H`.
3. **Hole filling (HF)** – same file: fill invalid pixels of the selected map from the other model.

The core module CS gives almost all of the gain (report, Fig. 3).

## Main results (report Tables 2–3)

| Dataset (images) | DP2-H+ AbsRel / δ₁ / RMSE | CoScale AbsRel / δ₁ / RMSE | AbsRel change |
| --- | --- | --- | --- |
| **NYU Depth V2 test (654), course protocol** | 0.1152 / 89.82% / 0.495 m | **0.1012 / 93.07% / 0.460 m** | **−12.14%** |
| KITTI selected val (1000) | 0.1158 / 88.56% / 3.207 m | 0.0865 / 95.61% / 2.806 m | −25.3% |
| ETH3D high-res, scene-equal (454) | 0.1143 / 88.00% / 0.886 m | 0.0903 / 93.15% / 0.746 m | −21.0% |
| DIODE val (771) | 0.9622 / 69.22% / 15.60 m | 0.8918 / 66.14% / 14.78 m | −7.3% (δ₁ −3.1 pp) |
| Sintel Final, held-out scenes (300) | 0.8074 / 37.85% / 152.97 m | 0.7887 / 36.06% / 146.60 m | −2.3% (δ₁ −1.8 pp) |

Tables: [`results/nyu/summary.csv`](results/nyu/summary.csv), [`results/external/main_metrics.csv`](results/external/main_metrics.csv),
[`results/sintel/main_scopes.csv`](results/sintel/main_scopes.csv). Limitations (DIODE indoor, unseen Sintel scenes,
per-frame scale jumps on video) are discussed in the report, Sec. 5.8 and 6.

## Method names

The development logs used experiment numbers. The code, result tables and documents in this
folder use the report names; `coscale.variants.LEGACY_NAMES` holds the mapping for archived files.

| Report name | Code / CSV key | Legacy key | Meaning |
| --- | --- | --- | --- |
| DP2-H+ | `dp2_hplus` | `E0_H+` | Depth Pro 2-H+ single-image mode (main baseline) |
| MoGe-2-L | `moge2` | `E0_MoGe` | auxiliary model, also a baseline |
| MA-Student | `ma_student` | `E0_Student_PointMap` | MetricAnything Student-PointMap, auxiliary model |
| Oracle-f / Oracle-s | – | `E1` / `E2` | true focal length / best per-image factor (diagnosis only) |
| Cue-f / Cue-d | `cue_focal` / `cue_depth` | `E3` / `E4` | one cue only |
| Fuse-Mean / Fuse-Fixed | `fuse_mean` / `fuse_fixed` | `E5_simple_mean` / `E5_fixed_weight` | fusion ablations |
| **CoScale-S** | `coscale_s` | `E5_adaptive` | Consensus Scale only (core module) |
| CoScale-SV | `coscale_sv` | `E6_select` | CS + validity selection |
| **CoScale** | `coscale` | `E12d` | CS + VS + HF, **frozen method** |
| CoScale-HF1 | `coscale_hf1` | `E12e` | fill only in the MA-Student branch |
| Student+Fill | `student_fill` | `X_student_primary` | MA-Student filled from DP2-H+ |
| CoScale+LR | `coscale_lr` | `E12c_fixed` | secondary candidate with local repair |
| Fill-Only, LR, LR-Only, CS+LR | `fill_only_*`, `lr_finite`, `lr_only`, `cs_lr` | `E7`–`E10` | dropped development variants |

The frozen configuration file keeps its original label `"protocol": "E12d-v1"`; renaming it would
change its SHA-256, which is recorded in every prediction cache.

## Layout

| Path | Content |
| --- | --- |
| `coscale/` | the method: `consensus_scale.py`, `invalid_pixels.py`, `pipeline.py` (fuse, cache I/O, selftest), `variants.py` (nine compared methods), `local_repair.py` (CoScale+LR) |
| `frozen/` | **byte-identical** frozen files: `frozen_config.json` (model hashes, thresholds), `run_gpu.py` (GPU runner; its hash is part of every cache key), `sintel_split.json` |
| `scripts/` | `setup_models.py`, `infer.py` (RGB → depth), `prepare_nyu.py`, `prepare_sintel.py`, `cache_manifest.py`, `seal_variants.py`, `score.py` |
| `external/` | KITTI / ETH3D / DIODE staging, sealing, scoring and aggregation (+ CPU unit tests) |
| `temporal/` | Sintel track-based jitter diagnostic (report Sec. 6) |
| `demo/` | depth-aware background blur (`render_blur.py`) and NYU case figures |
| `audit/` | scripts that re-check archived runs on the original evaluation disk (they read legacy keys) |
| `tests/` | CPU tests: bitwise match with the evaluated release, selftest, end-to-end seal → score |
| `results/` | metric tables (`nyu/`, `sintel/`, `external/`, `ablation/`, `runtime/`, `temporal/`, `failure_cases/`); `archive/` keeps raw bundles unchanged |
| `docs/` | protocols, round reports and the research log (archived; names updated) |

## Reproduce

Run from `part3/coscale/`. Python 3.12.

**CPU checks** (no GPU, no data):

```bash
python -m pip install -r requirements.txt
python -m coscale.pipeline selftest
python -m unittest discover -s tests -v          # includes a bitwise check against the evaluated release
(cd external && python -m unittest -v test_cpu)
```

**Recompute the external tables** from the published per-image scores:

```bash
mkdir -p work && gzip -dc results/external/per_image.csv.gz > work/per_image.csv
(cd external && python aggregate.py ../work/per_image.csv ../work/external)
```

**GPU setup** (Linux, CUDA with BF16; measured with PyTorch 2.9.1+cu130 on an RTX 4090):

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python scripts/setup_models.py --base work/models --apple work/apple          # ~6.2 GB, SHA-256 checked
```

**One image → metric depth**:

```bash
python scripts/infer.py /path/to/image.png --base work/models --apple work/apple --out work/one --cache-root work/cache
```

The output `work/one/<stem>.npz` holds `depth` (camera-axis Z in meters, original size), `mask`
and `diagnostics_json` (scale, fallback reason, branch, filled pixels).

**NYU course evaluation** (official `testNdxs`, filled depth, crop `[45:471, 41:601]`, 0.001–10 m, no alignment):

```bash
python scripts/prepare_nyu.py --labeled nyu_depth_v2_labeled.mat --splits splits.mat --out work/nyu
python scripts/infer.py work/nyu/rgb --base work/models --apple work/apple --out work/nyu_pred --cache-root work/cache
python scripts/cache_manifest.py work/nyu/rgb --cache-root work/cache --out work/nyu/inputs.csv
python scripts/seal_variants.py --inputs work/nyu/inputs.csv --out work/nyu_sealed
python scripts/score.py --manifest work/nyu/truth.csv --predictions work/nyu_sealed/sealed.csv --out work/nyu_scores
```

Compare `work/nyu_scores/summary.csv` with `results/nyu/summary.csv`. Sintel uses
`scripts/prepare_sintel.py`; KITTI, ETH3D and DIODE use `external/` (see `docs/PROTOCOL_external.md`).

## Cost (NYU, RTX 4090)

DP2-H+ 45.95 ms and 6.04 GiB; MoGe-2-L 57.12 ms and 3.20 GiB; MA-Student 57.13 ms and 3.20 GiB
(median per image, PyTorch peak reserved memory). Fusion: 27 ms on one CPU thread. The summed model
time is about 3.5× that of DP2-H+; end-to-end latency was not measured
([`results/runtime/nyu_model_runtime.csv`](results/runtime/nyu_model_runtime.csv)).

## Visual examples

The [NYU case figures and blur demonstration](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/d79cc1e3eb619d089524bb628ab61f7e08cf7afe/part3/demo/part3_submission_assets.zip) include examples of improvement, near-median change and regression. The [case table](results/failure_cases/nyu_cases.csv) records the scores. The [course demo package](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/d79cc1e3eb619d089524bb628ab61f7e08cf7afe/part3/demo/depth_results.zip) includes the required side-by-side video. Rendering instructions and blur settings are in the [original demo notes](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/d79cc1e3eb619d089524bb628ab61f7e08cf7afe/part3/demo/README.md).

## Provenance

Developed by Chenrui Xiang on branch `part3-research-log`. This folder is a cleaned copy: the
method code was restructured and renamed, and `tests/test_coscale.py` checks that all nine
predictions stay bitwise identical to the evaluated release on synthetic inputs.

The [original reproduction guide](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/d79cc1e3eb619d089524bb628ab61f7e08cf7afe/part3/REPRODUCE.md) documents the evaluated release.
