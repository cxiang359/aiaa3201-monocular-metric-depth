#!/usr/bin/env bash
# Focal-gap experiment on cv-a6000. Usage: bash run_gap.sh [models...]   (default: all three)
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ~/p3_gap/env
export HF_ENDPOINT=https://hf-mirror.com
cd "$(dirname "$0")/../.."
CLIPS=${CLIPS:-"bonn:balloon2 bonn:crowd2 bonn:person_tracking2"}
MODELS=${@:-"dp2-h dp2-l unidepthv2-l moge2-l"}
for m in $MODELS; do
  python part3/focal_gap/gap_run.py --model $m --clips $CLIPS --data ~/p3_data \
    --out ~/p3_gap/results --raw ~/p3_gap/raw || echo "FAIL $m"
done
echo RUN_DONE
