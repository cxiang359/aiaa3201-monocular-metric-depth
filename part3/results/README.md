# Part 3 results and checks

Start with the [main result table](../README.md#main-result), [Round 4 NYU and Sintel report](ROUND4.md), and [Round 5 external report](ROUND5.md). These tables report E12d and the matching raw Depth Pro 2-H+, preserve scopes and evaluation rules, and report degradation along with gains.

| Evidence | Location |
| --- | --- |
| Official NYU 654-image course evaluation and nine comparison methods | [Summary](round4/nyu/summary.csv) · [Per-image scores](round4/nyu/per_image.csv) |
| Sintel full and independent scopes, scene effects and cutoff checks | [Scopes](round4/main_scopes.csv) · [Scene/family statistics](round4/sequence_and_family.csv) · [Range sensitivity](round4/range_sensitivity.csv) · [Independent holdout](../e12d/holdout_300/RESULTS.md) |
| Full Round 4 CSVs, including all Sintel sensitivity rows, scripts and timing log | [Archive](round4/round4-final-metrics.tar.gz). The original archived launch script expects the staging layout used on the experiment machine. Use [REPRODUCE.md](../REPRODUCE.md) for fresh setup. |
| DIODE / KITTI / ETH3D full protocol and metric coverage | [Main table](../external/results/main_metrics.csv) · [Per-image rows](../external/results/per_image.csv.gz) · [DIODE indoor/outdoor](../external/results/diode_domain_metrics.csv) · [Scene breakdown](../external/results/per_scene.csv) · [Paired ablations](../external/results/paired_ablation.csv) |
| Runtime and memory | [NYU audit](round4/nyu/efficiency/RESULTS.md) · [NYU per-model CSV](round4/nyu/efficiency/model_runtime.csv) · [Sintel held-out GPU log](../e12d/holdout_300/holdout_gpu_runtime.json) · [Round 5 per-model CSV](../external/results/model_runtime.csv). The NYU audit also documents the full-batch wall time and the timing boundaries. |
| Video consistency | [Six-clip jitter](../e12d/temporal_holdout/RESULTS.md) · [Sensitivity to weighting](../e12d/temporal_holdout/SENSITIVITY.md) · [Course rollercoaster and application](../demo/README.md) |

Dataset splits, masks, clipping and aggregation affect the result. NYU uses the supplied course protocol. Sintel needs a separate report for the held-out scenes, as its full set overlaps development. KITTI selected validation and ETH3D public training scenes measure external validation in this project. Within-clip Sintel temporal alignment is confined to the jitter diagnostic. See [model and protocol details](../REPRODUCE.md).
