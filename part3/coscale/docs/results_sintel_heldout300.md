> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# Fourth round: independent Sintel holdout, first batch

## Decision

Frozen CoScale does **not** clear the 5% mean improvement gate on this holdout and is not supported as a uniform replacement for raw H+. On the six equally weighted Sintel Final sequences, it reduces AbsRel **2.32%** and mean per-image RMSE **4.16%**, but reduces delta1 **1.79 percentage points**. The three scene families are correlated internally and should not be extrapolated to all inputs. Keep CoScale and the full comparison frozen; do not retune on these held-out images.

| Method | AbsRel ↓ | δ₁ ↑ | Avg. per-image RMSE (m) ↓ |
|---|---:|---:|---:|
| Raw Depth Pro 2 H+ | 0.807424 | 37.846% | 152.968 |
| Raw MoGe-2-L | 0.763618 | 30.561% | 155.269 |
| Raw Student PointMap | 0.744760 | 28.884% | 148.176 |
| CoScale-S scale only | 0.778518 | 38.893% | 153.040 |
| CoScale-SV selection only | 0.789749 | 36.055% | 146.829 |
| CoScale-HF1 single-sided filling | 0.789060 | 36.057% | 146.692 |
| **CoScale two-sided filling** | **0.788721** | **36.058%** | **146.605** |
| Student primary + H+ holes | 0.738665 | 28.891% | 147.611 |
| CoScale+LR | 0.697624 | 31.198% | 146.998 |

- Against H+, CoScale improved AbsRel in 104 frames, tied 44 and worsened 152. It lowered mean AbsRel in only 2/6 sequences and 1/3 families. Cave improved from 0.989596 to 0.878841, but Alley and Temple worsened. Worst frame-level AbsRel increase was 0.358903 at cave_2/0019.
- Fails the intended invalid-prediction subgroup test: of 177 images with at least one invalid raw H+ pixel, mean AbsRel **0.808539 → 0.833746** (+3.12%, worse), delta1 **41.402% → 35.867%** (−5.53 pp); RMSE fell. On the 123 entirely valid raw H+ images, mean AbsRel declined 10.16%, but 39 images worsened and mean RMSE rose from 11.619 to 11.823 m. Neither subgroup supports an unconditional protection claim.
- CoScale fills pixels on 165 frames; compared to CoScale-SV, all 165 improve AbsRel and 135 tie. The mean extra gain is only **0.13%** relative to CoScale-SV. Most trade-offs arose before the hole-fill stage. CoScale+LR and Student-primary can lower mean AbsRel more, but both lose more delta1; do not promote them post hoc on this holdout.
- With a joint 100 m cap CoScale worsened all three metrics (AbsRel **0.520417 → 0.531559**, delta1 **44.579% → 40.507%**, RMSE **9.499 → 9.923 m**). At joint 200 and 500 m, mean AbsRel and RMSE also worsen. Fixed true pixels up to 100 m do not reverse the main AbsRel result at any tested prediction cap. The 1,000 m aggregate improvement is therefore range-dependent.

## Reproducibility and scope

Frozen protocol: [PROTOCOL.md](../PROTOCOL.md). Official Final frames from alley_1, alley_2, cave_2, cave_4, temple_2 and temple_3, 50 each, total 300. Raw inputs and labels were CRC-verified. Three frozen passes produced 900 inference caches, all 300 images represented in all nine methods. All 2,700 comparator arrays were SHA-256 sealed before scoring; an independent pass rechecked all 2,700 hashes and main metrics. Full sensitivity output has 24,300 rows. Data, weights and dense predictions are kept on the user's cloud volume, not Git.

RTX 4090 with 49,140 MiB and driver 595.84, Torch 2.9.1+cu130. Preflight 57.880 s; full GPU invocation (including staging, cache writes and final fusion) **253.736 s**. Peak reserved per model H+/MoGe/Student **6.74/3.13/3.13 GiB**. Subsequent comparison/score was CPU. See [runtime](holdout_gpu_runtime.json), [subgroups and sequence metrics](holdout_readout.csv), [paired frames](paired_frames.csv) and [sensitivity](summary.csv).

This report is **only** the first 300-frame independent holdout. Full Sintel (1,064), NYU (654), and annotated video jitter have not been scored. A different dataset or deployment range should be specified prospectively and assessed separately.