> Archived from branch `part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that branch's layout.

# External evaluation | Round 5

[Final report](../results/ROUND5.md) · [Formal protocol](PROTOCOL.md) · [Frozen manifest](frozen_manifest.csv.gz) · [Main results](results/main_metrics.csv)

Primary test uses CoScale and original H+ on identical RGB images. CoScale-S/CoScale+LR are fixed auxiliary comparisons. The three datasets were scored separately. The manifest publishes public sample identities, geometry and file hashes.

| Dataset | Source | Data convention |
| --- | --- | --- |
| DIODE | [Depth validation](https://diode-dataset.org/) | 771 image/depth/mask triples, 0.001–350 m. The held-out plane check supports camera-axis depth. Additional results use a joint 80 m cap. |
| KITTI | [Selected validation](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) | 1,000 images, aligned RGB and 16-bit PNG depth, raw depth units divided by 256. Use the original selected validation crop and 0.001–80 m range. Obtain official access as required. |
| ETH3D | [High-resolution multi-view data and depth](https://www.eth3d.net/datasets) | 454 views over 13 public training scenes. Use distorted DSLR JPGs paired with the matching little-endian float32 official depth maps, 0.001–100 m and scene-equal aggregation. |

## Commands

Use the CPU environment in [REPRODUCE.md](../REPRODUCE.md). Commands here assume the working directory is `part3/`. Prepare correctly matched files before generating inputs. `paired_lists.py` inventories DIODE and KITTI archives. `read7z.py` streams ETH3D members using system libarchive. Confirm each frozen identity, byte hash and shape.

1. Run `python external/stage_rgb.py sources.csv work/external_batch`. Generate `sources.csv` with columns `image_id,source` in the frozen order as described by the CLI. Preserve native orientation.
2. Run the [frozen predictor](../e12d/infer_rgb.py) on the batch PNG folder with a shared cache. Create a batch input CSV with `python e12d/cache_manifest.py work/external_batch --rgb-manifest work/external_batch/rgb_manifest.csv --cache-root work/cache --out work/external_inputs.csv`. The manifest preserves the original dataset IDs even though staged PNG filenames are numbered.
3. Run `python external/seal_cpu.py --inputs work/external_inputs.csv --baseline e12d --out work/external_sealed`.
4. Run `python external/score_external.py --truth truth.csv --sealed work/external_sealed/sealed.csv --out scores.csv`. The truth manifest columns are `dataset,image_id,scene,group,truth,mask,height,width,geometry`. Use the same image IDs as the RGB input, `geometry=axial` for the verified DIODE convention, and official masks where applicable. `scene` and `group` both name the scene for ETH3D. Group correlated images by their source sequence for the paired uncertainty statistic.
5. Combine verified score rows with one header and run `python external/aggregate.py scores.csv work/external_metrics`. The expected full-size output has 20,025 main per-image/method rows and 6,939 DIODE sensitivity rows. Compare to [the archived per-image rows](results/per_image.csv.gz). A valid small batch only certifies that batch.

Report model time, loading, and memory under the original measurement definition in [model_runtime.csv](results/model_runtime.csv). Runtime totals measure aggregate logged computation rather than the cost of rented hardware.
