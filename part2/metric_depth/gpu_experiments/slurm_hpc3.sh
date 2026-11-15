#!/usr/bin/env bash
#SBATCH --job-name=cv-depth
#SBATCH --partition=acd_u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' 'Submit this script using sbatch; do not run GPU inference on the login node.' >&2
    exit 2
fi
cd -- "${SLURM_SUBMIT_DIR:?}"
export RUN_ROOT="$PWD"
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$RUN_ROOT/env"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# Do not set CUDA_VISIBLE_DEVICES: Slurm has already assigned the device.
nvidia-smi
python -c 'import torch; print("torch",torch.__version__,"runtime",torch.version.cuda,"CUDA",torch.cuda.is_available()); assert torch.cuda.is_available(), "A CUDA-enabled environment is required"'
bash run_gpu.sh
