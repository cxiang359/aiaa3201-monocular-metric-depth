#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONIOENCODING=utf-8
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
# Preserve Slurm's CUDA_VISIBLE_DEVICES; never force the physical GPU number.
DATA_DIR="${DATA_DIR:-$PWD/data}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$PWD/weights/unidepth-v2-vits14}"
SOURCE_DIR="${SOURCE_DIR:-$PWD/vendor/UniDepth}"
RESULT_DIR="${RESULT_DIR:-$PWD/results/nyu_gpu_resolution_v1}"
common=(--data "$DATA_DIR" --weights "$WEIGHTS_DIR" --upstream "$SOURCE_DIR" --output "$RESULT_DIR" --device cuda)
python gpu_experiments.py check "${common[@]}"
python -m pip freeze > "$RESULT_DIR/pip_freeze.txt"
python -m unittest -v test_gpu_experiments
python -u gpu_experiments.py smoke "${common[@]}" --level default --limit 2
python -u gpu_experiments.py sweep "${common[@]}"
python -u gpu_experiments.py final "${common[@]}"
python -u finish_results.py all --data "$DATA_DIR" --output "$RESULT_DIR"
python gpu_experiments.py export --output "$RESULT_DIR"
