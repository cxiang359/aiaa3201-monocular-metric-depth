#!/usr/bin/env bash
# HKUST(GZ) HPC3: scoped internal repositories, no change to global user config.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export RUN_ROOT="$PWD"
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
python3 -c 'import shutil,sys; free=shutil.disk_usage(sys.argv[1]).free/2**30; print("Free GiB:",round(free,2)); assert free>=12, "Need at least 12 GiB for a new environment, caches and outputs; 20 GiB recommended"' "$RUN_ROOT"
export CONDA_PKGS_DIRS="$RUN_ROOT/conda_pkgs"
if [[ ! -x "$RUN_ROOT/env/bin/python" ]]; then
    conda create --yes --prefix "$RUN_ROOT/env" python=3.11 pip --override-channels -c http://harbor.internal.com:8081/repository/conda-hkust/main
fi
conda activate "$RUN_ROOT/env"
mirror=http://harbor.internal.com:8081/repository/pypi-hkust/simple
python -m pip install --no-cache-dir --index-url "$mirror" --trusted-host harbor.internal.com torch==2.5.1 torchvision==0.20.1
python -m pip install --no-cache-dir --index-url "$mirror" --trusted-host harbor.internal.com -r requirements-gpu.txt
python -c 'import torch; print("torch",torch.__version__,"wheel CUDA runtime",torch.version.cuda); assert torch.version.cuda is not None, "Internal mirror supplied a CPU-only wheel; do not submit the full job"'
python -m unittest -v test_gpu_experiments
printf '%s\n' 'Environment installed. GPU visibility is checked inside the Slurm allocation, not on the login node.'
