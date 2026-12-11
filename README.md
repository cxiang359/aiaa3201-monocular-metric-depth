# CoScale: Monocular Metric Depth Estimation and Video Consistency

AIAA 3201 Introduction to Computer Vision, Project 3 · HKUST(GZ)
Jinghan Zhao · Chenrui Xiang

This repository contains the code, evaluation protocols and result tables of our final report
(CVPR format, submitted on Canvas). We build the course baselines (stereo, frame-wise
and video relative depth, single-image metric depth), trace most of the metric error of
monocular depth models to one image-wide scale, and propose **CoScale**, a training-free,
single-image calibration of Depth Pro 2-H+ that reads a focal-length cue and a depth cue from two
other frozen models and falls back to the original prediction when the cues disagree.

## Results at a glance

| Part | Setting | Result |
| --- | --- | --- |
| 1 · Stereo | StereoSGBM, Middlebury v3 trainingQ (15 pairs) | MAE 1.974 px on 75.98% valid pixels |
| 1 · Frame-wise depth | Depth Anything V2-Small, course clip (70 frames) | global scale flickers by 1.80% per frame |
| 2 · Video depth | Video Depth Anything-Small, offline | 0.48% per frame; drifts 5.4–5.7% at window seams |
| 2 · Metric depth | UniDepthV2-S, NYU test (654), course protocol | AbsRel 0.1109, δ₁ 89.45%, RMSE 0.393 m |
| 3 · Global factor | one factor fitted on the 795 NYU development images | AbsRel 0.1109 → 0.1032 (−6.96%) |
| **3 · CoScale** | **vs. Depth Pro 2-H+, NYU test (654), course protocol** | **AbsRel 0.1152 → 0.1012 (−12.14%), δ₁ +3.25 pp, RMSE −6.99%** |
| 3 · CoScale | KITTI / ETH3D / DIODE / held-out Sintel | AbsRel −25.3% / −21.0% / −7.3% / −2.3% |
| 3 · Analysis | focal-only correction of Depth Pro 2 (GeoAnchor) | fixes digital zoom (−42% / −48%); a better focal alone can hurt depth |

NYU course protocol: official `testNdxs`, filled depth, predictions resized to 480×640, crop
`[45:471, 41:601]`, ground truth and predictions in [0.001, 10] m, per-image metrics averaged over
654 images, no scale alignment. Limitations (lower δ₁ on DIODE indoor and unseen Sintel scenes,
scale jumps when applied frame by frame to video) are reported in Sec. 5.8 and 6 of the report.

## Visual results

**CoScale.** Three frozen models see the same RGB image; Consensus Scale fuses a focal-length cue
and a depth-ratio cue into one factor for Depth Pro 2-H+ and falls back to the original prediction
when the cues disagree.

![CoScale framework](report/figures/framework.png)

**NYU test cases** (largest gain, median, largest loss). Depth on one 0–10 m scale, absolute error on
one 0–2 m scale; left: image ID, factor *s*, AbsRel DP2-H+ → CoScale.

![Three NYU test cases](report/figures/nyu_cases.png)

**Depth-aware background blur** (course application) with identical settings for both depth maps.
The course-clip side-by-side video (RGB / DA V2-S / VDA-S) is in
[`part3/coscale/demo/depth_results.zip`](part3/coscale/demo/depth_results.zip).

![Background blur with DP2-H+ and CoScale](report/figures/application.png)

The full report is [`report/latex/main.pdf`](report/latex/main.pdf).

## Repository map

| Path | Content | Author |
| --- | --- | --- |
| [`part1/classical_stereo/`](part1/classical_stereo) | StereoSGBM disparity → metric depth on Middlebury; failure cases | C. Xiang |
| [`part1/mono_baseline/`](part1/mono_baseline) | frame extraction and frame-wise Depth Anything V2-Small | J. Zhao |
| [`part2/metric_depth/`](part2/metric_depth) | UniDepthV2-S on NYU (course protocol), GPU resolution study | C. Xiang |
| [`part2/video_depth/`](part2/video_depth) | Video Depth Anything-Small, side-by-side video, flicker and drift measurements (results of Parts 1B/2B in `results/`) | J. Zhao |
| [`part3/coscale/`](part3/coscale) | **CoScale** (main method): code, frozen configuration, tests, all result tables | C. Xiang (method), cleaned for release |
| [`part3/metric_scale_calibration/`](part3/metric_scale_calibration), [`part3/round2_calibration_refinement/`](part3/round2_calibration_refinement) | global-factor and scale + shift calibration of UniDepthV2-S | C. Xiang |
| [`part3/geoanchor/`](part3/geoanchor) | focal-only correction of Depth Pro 2 (Sec. 5.6) and the scale diagnosis of Sec. 3.4 | J. Zhao |
| `report/audit/` | audit of the Part 1A/2A results | C. Xiang |

The method names used in code and tables follow the report (`dp2_hplus`, `coscale_s`, `coscale`, ...);
[`part3/coscale/README.md`](part3/coscale/README.md#method-names) maps them to the experiment
numbers of the development logs.

## Getting started

Datasets, weights and upstream checkouts are not stored in git. Each part pins its own environment
and keeps its result tables next to its code; large intermediate outputs (frames, depth arrays,
videos) go to the ignored top-level `results/` folder.

```bash
git clone https://github.com/cxiang359/aiaa3201-monocular-metric-depth.git
cd aiaa3201-monocular-metric-depth
```

**Part 1A, stereo** (Middlebury `MiddEval3-data-Q.zip` and `MiddEval3-GT0-Q.zip` in the folder):

```bash
cd part1/classical_stereo
python -m pip install -r requirements.txt
python stereo.py prepare && python stereo.py run --lr-check
python verify_results.py --output results/<run>
```

**Parts 1B/2B, frame-wise and video depth** (from the repository root; upstream code in `external/`, weights in `data/weights/`):

```bash
python part1/mono_baseline/extract_frames.py --num_frames 100 --max_res 640
python part1/mono_baseline/run_da2_framewise.py --run_id p1b_da2s_v1
python part2/video_depth/run_vda.py --run_id p2b_vdas_v1
python part2/video_depth/compare_visualize.py --frames_idx 10 31 32 54 66
python part2/video_depth/temporal_eval.py
```

**Part 2A, metric depth** (UniDepth pinned at `8d8cfe4`):

```bash
cd part2/metric_depth
git clone https://github.com/lpiccinelli-eth/UniDepth.git vendor/UniDepth && git -C vendor/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
python -m pip install -r requirements-inference.txt
python prepare_assets.py --workers 8
python -u run_part2.py --device cuda --output results/nyu_cuda_new && python verify_part2.py --output results/nyu_cuda_new
```

**Part 3, CoScale** (CPU checks first, then the GPU pipeline):

```bash
cd part3/coscale
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# GPU inference on Linux with a BF16-capable CUDA device
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python scripts/setup_models.py --base work/models --apple work/apple
python scripts/infer.py image.png --base work/models --apple work/apple --out work/one --cache-root work/cache
```

See the [CoScale reproduction guide](part3/coscale/README.md#reproduce) for model setup and NYU evaluation, and the [external evaluation guide](part3/coscale/docs/EXTERNAL_README.md) for KITTI, ETH3D and DIODE.
Detailed run notes of Parts 1A/2A and of the global-factor baseline are in the READMEs of those folders (Chinese).

## Deliverables

* Report: CVPR camera-ready PDF (8 pages + references and supplement), submitted on Canvas.
* [Canvas demo package](part3/coscale/demo/depth_results.zip) contains the course RGB / DA V2-S / VDA-S video and the background-blur application.
* [Part 3 figure assets](part3/coscale/demo/part3_submission_assets.zip) include the three NYU comparisons, background-blur outputs and the RGB / H+ / CoScale video.
* Efficiency of every model (time, peak GPU memory, hardware, precision, input size) is listed in the
  report (Tables 1 and 4) and in `part3/coscale/results/runtime/`.

## Acknowledgements

We use the public code and weights of Depth Anything V2, Video Depth Anything, UniDepthV2,
Depth Pro 2, MoGe-2 and MetricAnything, the OpenCV StereoSGBM implementation, and the
Middlebury, NYU Depth V2, KITTI, ETH3D, DIODE, MPI Sintel, ARKitScenes, Bonn RGB-D, SR-RAW and
InFlux datasets. See the report's references for citations; licenses follow the upstream releases.
