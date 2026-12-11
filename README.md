<div align="center">

# CoScale: Training-Free Cross-Model Consensus for Monocular Metric Scale Calibration

**[Jinghan Zhao](mailto:jzhao469@connect.hkust-gz.edu.cn)** · **[Chenrui Xiang](mailto:cxiang359@connect.hkust-gz.edu.cn)**

HKUST(GZ) · AIAA 3201 Introduction to Computer Vision, Project 3

[![Report](https://img.shields.io/badge/Report-PDF-b31b1b.svg)](report/latex/main.pdf)
[![Code](https://img.shields.io/badge/Code-CoScale-1f6feb.svg)](part3/coscale)
[![Training-free](https://img.shields.io/badge/Training-free-2ea44f.svg)](#method)

<img src="report/figures/framework.png" width="92%" alt="CoScale framework">

</div>

> **TL;DR.** Monocular metric depth models get scene structure right but are often off by a
> single image-wide scale. CoScale calibrates the scale of Depth Pro 2-H+ from one image, with no
> training, by reading a focal-length cue and a depth-ratio cue from two other frozen models. It
> keeps the original prediction when the cues disagree. On NYU Depth V2 it lowers AbsRel by
> **12.1%**. On KITTI it lowers AbsRel by **25.3%**, and on ETH3D by **21.0%**.

## Abstract

Monocular metric depth models recover scene structure well, yet their predicted distances are often
**off by a single, image-wide factor**. We first build the course baselines and trace where metric
error comes from. Stereo matching obtains its metric scale entirely from calibration. Frame-wise
relative depth from Depth Anything V2 flickers by 1.8% per frame. Video Depth Anything stays stable
inside a window but drifts at window seams. On NYU Depth V2, a single scale factor fitted on
development images already lowers the AbsRel of UniDepthV2-S by 7%. Depth is proportional to the
focal length the network assumes, so the remaining scale error factors into **a focal-length error
and an inverse-depth bias**. We propose **CoScale, a training-free, single-image calibration** for
Depth Pro 2-H+. It reads a focal-length cue from MetricAnything Student and a depth-ratio cue from
MoGe-2, weights them by reliability and shrinks the result toward one. When the cues disagree it
keeps the original prediction. Under the course NYU protocol (654 test images, no test-time
alignment), CoScale **lowers AbsRel by 12.1%** relative to Depth Pro 2-H+, raises δ₁ by 3.3 points
and lowers RMSE by 7.0%. AbsRel also drops by **25.3% on KITTI and 21.0% on ETH3D**. We also report
where it falls short. On held-out Sintel scenes the gain is only 2.3% and δ₁ drops. Applied frame by
frame to video, the method causes scale jumps.

## Method

CoScale runs three frozen models on the same RGB image and outputs a rescaled Depth Pro 2-H+ map.

1. **Consensus Scale.** A focal-length cue (MetricAnything Student) and a depth-ratio cue (MoGe-2)
   each propose a scale factor for Depth Pro 2-H+. The two are fused by reliability and shrunk
   toward 1.
2. **Fallback gate.** When the cues disagree, CoScale returns the original Depth Pro 2-H+ prediction
   instead of guessing.
3. **No training, no test-time alignment.** All thresholds are frozen on development data in
   [`frozen/frozen_config.json`](part3/coscale/frozen/frozen_config.json) and are never tuned on a
   test set.

The implementation is in [`part3/coscale/coscale/`](part3/coscale/coscale). The fusion is plain
NumPy on the CPU and takes about 27 ms per image.

## Results

### NYU Depth V2 (654 test images, course protocol)

| Method | AbsRel ↓ | δ₁ (%) ↑ | RMSE (m) ↓ |
| :--- | :---: | :---: | :---: |
| *Course baseline and global calibration* | | | |
| UniDepthV2-S | 0.1109 | 89.45 | 0.393 |
| &nbsp;&nbsp;+ global factor (dev. fit) | 0.1032 | 89.78 | 0.389 |
| &nbsp;&nbsp;+ scale & shift + guided filter | 0.1011 | 89.90 | 0.388 |
| *Frozen pretrained models* | | | |
| Depth Pro 2-H+ (base model) | 0.1152 | 89.82 | 0.495 |
| MoGe-2-L | **0.0976** | 92.64 | **0.371** |
| MetricAnything Student | 0.1036 | 91.83 | 0.391 |
| *Ours, on top of Depth Pro 2-H+* | | | |
| CoScale-S (consensus scale only) | 0.1015 | 93.03 | 0.466 |
| **CoScale** | 0.1012 | **93.07** | 0.460 |
| &nbsp;&nbsp;rel. to Depth Pro 2-H+ | −12.14% | +3.25 pp | −6.99% |

Course protocol: official `testNdxs` split and filled depth. Predictions are resized to 480×640 and
cropped to `[45:471, 41:601]`. Ground truth and predictions are clipped to [0.001, 10] m. Metrics
are computed per image and averaged over the 654 images, with no scale alignment.

### Generalization (AbsRel / δ₁ % / RMSE m)

| Method | KITTI (1000) | ETH3D (454) | DIODE (771) | Sintel held-out (300) |
| :--- | :---: | :---: | :---: | :---: |
| Depth Pro 2-H+ | 0.1158 / 88.56 / 3.207 | 0.1143 / 88.00 / 0.886 | 0.9622 / **69.22** / 15.60 | 0.8074 / 37.85 / 152.97 |
| MoGe-2-L | 0.2174 / 42.32 / 4.557 | 0.1052 / 90.93 / 1.001 | 0.9701 / 51.06 / 16.83 | 0.7636 / 30.56 / 155.27 |
| MetricAnything Student | 0.0887 / 94.22 / **2.744** | 0.1080 / 91.38 / 0.949 | 1.0198 / 64.30 / 17.04 | **0.7448** / 28.88 / 148.18 |
| **CoScale** | **0.0865** / **95.61** / 2.806 | **0.0903** / **93.15** / **0.746** | **0.8918** / 66.14 / **14.78** | 0.7887 / 36.06 / **146.60** |
| CoScale vs. Depth Pro 2-H+ | −25.3% AbsRel | −21.0% AbsRel | −7.3% AbsRel | −2.3% AbsRel |

The best single model changes from dataset to dataset. MoGe-2-L is the strongest on NYU but
collapses on KITTI. CoScale improves on its base model on all four datasets.

**Limitations.** δ₁ drops on DIODE indoor (−11 pp) and on held-out Sintel (−1.79 pp). Applied
frame by frame to video, the fallback gate toggles near its threshold and causes scale jumps.
See Sec. 5.8 and 6 of the [report](report/latex/main.pdf).

### Course baselines

| Part | Setting | Result |
| :--- | :--- | :--- |
| 1A · Stereo | StereoSGBM, Middlebury v3 trainingQ (15 pairs) | MAE 1.974 px on 75.98% valid pixels |
| 1B · Frame-wise depth | Depth Anything V2-Small, course clip (70 frames) | global scale flickers 1.80% per frame |
| 2B · Video depth | Video Depth Anything-Small, offline | 0.48% per frame; 5.4–5.7% drift at window seams |
| 2A · Metric depth | UniDepthV2-S, NYU test (654) | AbsRel 0.1109, δ₁ 89.45%, RMSE 0.393 m |
| 3 · Focal-only analysis | GeoAnchor on Depth Pro 2 | fixes digital zoom (−42% / −48%); a better focal alone can hurt depth |

### Qualitative results

<p align="center">
  <img src="report/figures/nyu_cases.png" width="95%" alt="NYU test cases"><br>
  <em>NYU test images with the largest gain, the median gain and the largest loss. Depth is shown on one 0–10 m scale and absolute error on one 0–2 m scale.</em>
</p>

<p align="center">
  <img src="report/figures/application.png" width="95%" alt="Depth-aware background blur"><br>
  <em>Depth-aware background blur with identical settings for Depth Pro 2-H+ and CoScale depth.</em>
</p>

The side-by-side course video (RGB / DA V2-S / VDA-S) is in
[`depth_results.zip`](part3/coscale/demo/depth_results.zip).

## Installation

```bash
git clone https://github.com/cxiang359/aiaa3201-monocular-metric-depth.git
cd aiaa3201-monocular-metric-depth/part3/coscale
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v          # CPU-only checks
```

GPU inference needs Linux and a CUDA device with BF16 support:

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python scripts/setup_models.py --base work/models --apple work/apple
```

## Quick start

```bash
python scripts/infer.py image.png --base work/models --apple work/apple --out work/one --cache-root work/cache
```

## Reproducing the paper

Datasets, model weights and upstream checkouts are not stored in git. Each part pins its own
environment and keeps its result tables next to its code. Large intermediate outputs (frames, depth
arrays, videos) go to the top-level `results/` folder, which git ignores.

| Experiment | Guide |
| :--- | :--- |
| CoScale on NYU Depth V2 and Sintel | [`part3/coscale/README.md#reproduce`](part3/coscale/README.md#reproduce) |
| CoScale on KITTI, ETH3D, DIODE | [`part3/coscale/docs/EXTERNAL_README.md`](part3/coscale/docs/EXTERNAL_README.md) |
| Runtime and memory (Tables 1 and 4) | [`part3/coscale/results/runtime/`](part3/coscale/results/runtime) |

<details>
<summary><b>Course baselines (Parts 1 and 2)</b></summary>

**Part 1A, stereo.** Place `MiddEval3-data-Q.zip` and `MiddEval3-GT0-Q.zip` in the folder first.

```bash
cd part1/classical_stereo
python -m pip install -r requirements.txt
python stereo.py prepare && python stereo.py run --lr-check
python verify_results.py --output results/<run>
```

**Parts 1B/2B, frame-wise and video depth.** Run these from the repository root, with the upstream
code in `external/` and the weights in `data/weights/`.

```bash
python part1/mono_baseline/extract_frames.py --num_frames 100 --max_res 640
python part1/mono_baseline/run_da2_framewise.py --run_id p1b_da2s_v1
python part2/video_depth/run_vda.py --run_id p2b_vdas_v1
python part2/video_depth/compare_visualize.py --frames_idx 10 31 32 54 66
python part2/video_depth/temporal_eval.py
```

**Part 2A, metric depth.** UniDepth is pinned at commit `8d8cfe4`.

```bash
cd part2/metric_depth
git clone https://github.com/lpiccinelli-eth/UniDepth.git vendor/UniDepth && git -C vendor/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
python -m pip install -r requirements-inference.txt
python prepare_assets.py --workers 8
python -u run_part2.py --device cuda --output results/nyu_cuda_new && python verify_part2.py --output results/nyu_cuda_new
```

The READMEs of Parts 1A and 2A and of the global-factor baseline hold more detailed run notes, in
Chinese.

</details>

## Repository structure

```
├── part1/
│   ├── classical_stereo/          # 1A  StereoSGBM on Middlebury, failure cases
│   └── mono_baseline/             # 1B  frame extraction, frame-wise DA V2-Small
├── part2/
│   ├── metric_depth/              # 2A  UniDepthV2-S on NYU, GPU resolution study
│   └── video_depth/               # 2B  Video Depth Anything, flicker and drift
├── part3/
│   ├── coscale/                   # ★   CoScale: code, frozen config, tests, results
│   ├── metric_scale_calibration/  #     global-factor calibration of UniDepthV2-S
│   ├── round2_calibration_refinement/  # scale + shift calibration
│   └── geoanchor/                 #     focal-only correction, scale diagnosis
└── report/
    ├── latex/main.pdf             # final report (CVPR format)
    ├── figures/                   # figures used in this README
    └── audit/                     # audit of the Part 1A/2A results
```

The method names in code and tables follow the report (`dp2_hplus`, `coscale_s`, `coscale`, ...).
[`part3/coscale/README.md`](part3/coscale/README.md#method-names) maps them to the experiment
numbers in the development logs.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zhao2026coscale,
  title        = {{CoScale}: Training-Free Cross-Model Consensus for Monocular Metric Scale Calibration},
  author       = {Zhao, Jinghan and Xiang, Chenrui},
  year         = {2026},
  howpublished = {AIAA 3201 course project report, HKUST(GZ)},
  url          = {https://github.com/cxiang359/aiaa3201-monocular-metric-depth}
}
```

## Acknowledgements

This project builds on the public code and weights of
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2),
[Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything),
[UniDepth](https://github.com/lpiccinelli-eth/UniDepth),
Depth Pro 2, [MoGe](https://github.com/microsoft/MoGe) and MetricAnything,
and on the OpenCV StereoSGBM implementation. We evaluate on Middlebury, NYU Depth V2, KITTI, ETH3D,
DIODE, MPI Sintel, ARKitScenes, Bonn RGB-D, SR-RAW and InFlux. The report's reference list gives
the citations. Each model and dataset keeps the license of its upstream release.
