# Part 3 | Monocular metric depth calibration

AIAA3201 Project 3. This directory contains the frozen E12d implementation, evaluation protocols, experiment tables and reproducible demo scripts. Each prediction starts from one RGB image and returns camera-axis depth in metres. The base networks are Depth Pro 2-H+ (H with the official focal estimator), MoGe-2-L and MetricAnything Student-PointMap. Their weights stay frozen throughout.

E5 conservatively adjusts the H+ metric scale using the Student focal ratio and the MoGe/H+ depth ratio. E6 switches to Student when it has strictly fewer invalid pixels. E12d then fills invalid pixels from the other prediction if available. The unmodified H+ prediction is the primary baseline. E5, E6, E12c and the individual networks show which changes contributed to the outcome.

```mermaid
flowchart LR
    A[Single RGB image] --> H[Depth Pro 2-H+]
    A --> M[MoGe-2-L]
    A --> S[Student-PointMap]
    H --> E[E5 scale calibration]
    M --> E
    S --> E
    E --> C[E6 select by invalid-pixel count]
    S --> C
    C --> D[E12d fill invalid pixels]
    H --> D
    S --> D
    D --> O[Axial depth in metres]
```

| Directory or document | Contents |
| --- | --- |
| [REPRODUCE.md](REPRODUCE.md) · [e12d/](e12d/) | Environment, official assets and versioned weights, single-image prediction, and NYU/Sintel scoring |
| [results/](results/) · [external/](external/) | NYU/Sintel and DIODE/KITTI/ETH3D results, tables, ablations, split definitions, runtime and external scoring |
| [demo/](demo/) | Three NYU difficult cases, the depth-aware blur output, and the rollercoaster application notes |
| [RESEARCH_LOG.md](RESEARCH_LOG.md) · [history/](history/) | Literature and development decisions, DynamicReplica video pilot, and rounds 1–3 |
| [REFERENCES.md](REFERENCES.md) | The course reading list and the additional models and data used here |

## Main result

| Scope | Images | AbsRel ↓, H+ → E12d | AbsRel reduction | δ₁ change | RMSE ↓, H+ → E12d |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NYU Depth V2 official test** | 654 | 0.115169 → 0.101182 | **12.14%** | +3.25 pp | 0.494891 → 0.460282 m |
| KITTI selected validation | 1,000 | 0.115824 → 0.086520 | 25.30% | +7.06 pp | 3.2068 → 2.8063 m |
| ETH3D high-res public training split | 454 | 0.114300 → 0.090335 | 20.97% | +5.15 pp | 0.8862 → 0.7461 m |
| DIODE validation | 771 | 0.962222 → 0.891805 | 7.32% | −3.08 pp | 15.5962 → 14.7806 m |
| Sintel Final, full public depth set | 1,064 | 3.192350 → 1.085566 | 65.99% | +3.81 pp | 87.401 → 78.181 m |
| Sintel Final, held-out scenes within that set | 300 | 0.807424 → 0.788721 | 2.32% | −1.79 pp | 152.968 → 146.605 m |

The NYU table uses the course’s RGB-only protocol. KITTI, ETH3D and DIODE use their frozen local protocols. Sintel's full result includes development scenes and is sensitive to distance bounds and scene mix. The independent Sintel split and DIODE show that lower mean relative error can come with a lower δ₁. Results compare against the same-run H+ baseline. Published leaderboard numbers use separate protocols.

On NYU, E5 alone reduces AbsRel by 11.86%. On KITTI it is within about 0.03% relative AbsRel of E12d, and on ETH3D it improves AbsRel and δ₁ further at slightly higher RMSE. Three model forward passes are the cost of the full RGB-only pipeline. See the [Round 4 results](results/ROUND4.md) and [Round 5 results](results/ROUND5.md). Per-model latency and peak GPU memory are documented for [NYU](results/round4/nyu/efficiency/RESULTS.md) and [the external datasets](external/results/model_runtime.csv).

## Visual examples and application

[Three NYU cases and the generated appearance comparison](demo/) cover large improvement, a median case and the largest AbsRel regression. The archive preserves exact sample IDs, a fixed geometry and colour scale, per-image metrics, and figure-generation code. Images and MP4s containing benchmark frames are in the group's Canvas materials. The separate course [RGB / frame-wise / video-depth comparison](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/part1b-2b/results/videos/part1b_2b_davis.mp4) is available in the Part 1B / 2B branch.

The final course PDF and `depth_results.zip` are Canvas deliverables. The source tree supplies the public code and experiment evidence for that report.
