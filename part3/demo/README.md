# Difficult cases and depth-aware application

**Canvas demo package.** [Download `depth_results.zip`](depth_results.zip). It contains the course RGB/Depth Anything V2-Small/Video Depth Anything-Small comparison on all 70 frames of the clip (`1_side_by_side/`, original 24 fps plus a half-speed copy and a still frame), the H+/E12d application on NYU `001136` (`2_application/application_blur.png` and `application_blur.mp4`), and a `README.txt` with the settings. Both application panels use the same blur settings.

**Report figure assets.** [Download `part3_submission_assets.zip`](part3_submission_assets.zip) for the three full NYU case figures (`001136`, `001401`, `000089`), the depth-aware blur PNG and MP4, the Part 3 RGB / H+ / E12d rollercoaster comparison, and the verification record.

![Three official NYU test cases, showing paired depth error](nyu_case_metrics.svg)

The cases are the highest, median and lowest absolute AbsRel gains on the 654-image NYU test set. See [case metrics and captions](cases.csv) and [independent file checks](verification.json). RGB and depth use original image coordinates. In the course figures the depth colour scale is 0–10 m and absolute error is drawn on a shared 0–2 m scale over the official scoring support.

| Image | Difficulty and effect | AbsRel H+ → E12d |
| --- | --- | ---: |
| `001136` | Low-texture wall in a dark room. Scale 0.771 reduces the boxed-region mean error from 1.33 to 0.37 m. | 0.3682 → 0.0557 |
| `001401` | Desk and chair boundary. Scale 0.994 leaves most boundary error in place. | 0.1185 → 0.1169 |
| `000089` | Shelf boundary. Scale 1.106 increases an existing local error from 0.89 to 1.70 m. | 0.3256 → 0.4352 |

All three keep the H+ branch and match E5. They illustrate the capabilities and limitations of a whole-image scale correction.

## Depth-aware background blur

The submitted visual example is NYU `001136`. Use the same threshold (2.75 m), transition (0.50 m), and Gaussian radius (10 px) with both estimates. Apply a blur blend weight of zero at or below the threshold and increase it linearly to one through the transition. Invalid estimates leave RGB unblurred. The depth change alters where blur begins. Visual appearance by itself cannot establish metric accuracy.

For a picture you have permission to use, render a standalone comparison from saved predictions:

```bash
python demo/render_blur.py image.png --hplus hplus.npz --e12d e12d.npz --out work/blur.png
```

The [archived renderer](build_nyu_assets.py) reconstructs the course figure layouts from the original sealed results and per-image score files. If running that archive renderer, use the original Round 4 directory layout in the script, including `staged_nyu/`, `sealed_completion_20261208_nyu/`, `scored_completion_20261208_nyu/`, the FFmpeg binary and the existing rollercoaster artifact. For fresh predictions, the standalone command above needs only RGB and the two depth arrays.

## Rollercoaster

The official [Video Depth Anything source clip](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/assets/example_videos/davis_rollercoaster.mp4) contains 70 frames at 24 fps. The Part 3 comparison shows RGB, H+ and E12d at the original rate with a fixed logarithmic 1–100 m depth colour scale. The official clip has no depth labels. The branch trace stayed on calibrated H+ for all 70 frames. The [trace](../results/round4/rollercoaster_completion_20261208/branch_timeline.csv) and [metadata](../results/round4/rollercoaster_completion_20261208/summary.json) record the actual run.

The course's separate [Part 1B/2B RGB / relative-depth comparison](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/part1b-2b/results/videos/part1b_2b_davis.mp4) compares frame-wise Depth Anything V2-Small and offline Video Depth Anything-Small. The [Canvas demo package](depth_results.zip) includes the course relative-depth comparison and the E12d application. The additional E12d metric-depth rollercoaster comparison and the three full NYU report compositions are separate supporting materials.
