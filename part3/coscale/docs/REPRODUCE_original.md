> Archived from branch `part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that branch's layout.

# Reproduce Part 3

Run the commands from `part3/`. Use fresh output folders for independent runs. This method uses three pretrained models and has no training or fine-tuning step.

## CPU verification

Use Python 3.12. The evaluation uses NumPy and Pillow. NYU staging also uses h5py and SciPy. Matplotlib is needed for the case renderer. ETH3D `.7z` extraction uses system libarchive. Use FFmpeg or another H.264 encoder to render a demo video.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python e12d/e12d.py selftest
(cd external && python -m unittest -v)
```

To recompute reported Round 5 metrics from the verified public score rows:

```bash
mkdir -p work
gzip -dc external/results/per_image.csv.gz > work/external_per_image.csv
python external/aggregate.py work/external_per_image.csv work/external_recomputed
```

## Prepare the exact GPU runner

The measured environment used Linux x86-64, Python 3.12, NVIDIA driver 595.84 and PyTorch 2.9.1+cu130. NVIDIA CUDA execution with BF16 support is required for H+. The locked settings are H+ BF16, MoGe and Student FP16, and resolution level 9 for the MoGe family. The runner validates its own file hash and the model configurations. Keep the original file bytes when copying it. Hardware memory use depends on native image dimensions.

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
python e12d/setup_models.py --base work/models --apple work/apple
python e12d/setup_models.py --base work/models --apple work/apple --check
```

Asset preparation uses Git and the public upstream release endpoints. The script verifies the four weight files, Apple configuration, source revisions and clean source checkouts. Weight downloads total about 6.2 GB. The source and model licenses are provided by the upstream distributors. You can stage equivalent files manually in this layout and run the same check.

| From | File in local working directory |
| --- | --- |
| [Apple H @ 68426c7](https://huggingface.co/apple/DepthPro2-H/tree/68426c7) | `work/apple/hf_model/config.json`, `work/apple/hf_model/model.safetensors` |
| [Apple focal @ 622659d](https://huggingface.co/apple/DepthPro2-focal/tree/622659d) | `work/apple/hf_weights/focal.safetensors` |
| [MoGe-2 ViT-L weights](https://huggingface.co/Ruicheng/moge-2-vitl/tree/39c4d5e957afe587e04eec59dc2bcc3be5ecd968) | `work/models/weights/moge-2-vitl.pt` (upstream `model.pt`) |
| [Student-PointMap weights](https://huggingface.co/yjh001/metricanything_student_pointmap/tree/8f1f08c53c683d4e19864601dfaf78515f29a63b) | `work/models/weights/student_pointmap.pt` |
| [MoGe code](https://github.com/microsoft/MoGe/tree/42acd8f46e974f5e0548ecd72315d1d7df2cb6f4) · [Student code](https://github.com/metric-anything/metric-anything/tree/616a5e6762f5fc40d1a4ef990fee04c800532f59) · [utils3d](https://github.com/EasternJournalist/utils3d/tree/3fab839f0be9931dac7c8488eb0e1600c236e183) | Separate checkouts under `work/models/vendor/src/` at the revisions recorded in [setup_models.py](e12d/setup_models.py) |

The known-good evaluation used pre-staged copies of these releases. This public setup adds an upstream download path. The verification notes describe what was executed on the published tree.

## One RGB image → metric depth

```bash
python e12d/infer_rgb.py /path/to/input.png --base work/models --apple work/apple \
  --out work/one_image --cache-root work/cache
python -c 'import numpy as n; z=n.load("work/one_image/input.npz", allow_pickle=False); print(z["depth"].shape, z["mask"].sum(), z["diagnostics_json"])'
```

The NPZ contains original-image-size `depth` in metres along the optical axis, a boolean `mask` and `diagnostics_json` with scale and branch. The base model passes share the same input and run sequentially. A directory input expects PNGs with distinct stems. A single image can also be a JPEG. The RGB-only runner neither consumes labels nor calibrates against ground truth.

## Course NYU evaluation

Download the [NYU labeled MATLAB file](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) and the standard [795/654 splits file](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat) identified by the course handout. The stager uses the official `testNdxs` indexes converted to zero-based IDs, preserves image geometry, and uses the filled metric depth in `depths`.

```bash
python e12d/prepare_nyu.py --labeled /path/to/nyu_depth_v2_labeled.mat \
  --splits /path/to/splits.mat --out work/nyu
python e12d/infer_rgb.py work/nyu/rgb --base work/models --apple work/apple \
  --out work/nyu_predictions --cache-root work/cache
python e12d/cache_manifest.py work/nyu/rgb --cache-root work/cache --out work/nyu/inputs.csv
python e12d/comparators.py --inputs work/nyu/inputs.csv --out work/nyu_sealed
python e12d/score.py --manifest work/nyu/truth.csv --predictions work/nyu_sealed/sealed.csv --out work/nyu_scores
```

The seal contains nine comparisons including raw H+, CoScale-S, CoScale-SV and CoScale. The scorer checks the per-method hashes and coverage. It uses the Python crop `[45:471, 41:601]`, filled finite GT within 0.001–10 m, a shared valid mask, and uniform prediction clipping. AbsRel, strict δ₁ and RMSE are averaged per image across 654 images. Compare `summary.csv` with the [original NYU summary](results/round4/nyu/summary.csv). Exact output hashes additionally depend on image serialization and the inference environment.

## Additional data and demos

- **Sintel Final.** Use [official Final frames and depth](https://sintel.is.tue.mpg.de/depth), the [frozen sequence roles](e12d/sintel_split.json) and [protocol](e12d/PROTOCOL.md). Stage all 1,064 RGB and label pairs. Record the 300 independently held-out frames separately. The same runner, cache manifest and seal steps apply. The scorer expects `dataset=sintel` with `.dpt` labels, matching frame IDs and known sequence/family keys.
- **DIODE, KITTI and ETH3D.** Use the [frozen manifest](external/frozen_manifest.csv.gz), [dataset conventions](external/README.md) and [scoring protocol](external/PROTOCOL.md). These protocols use different valid distance ranges and dataset-specific formats.
- **Cases and demo.** See [demo instructions](demo/README.md) for the rendering tool, the three predeclared NYU sample IDs and the video metadata. Raw imagery and private archives are not required to inspect the public metric tables.
