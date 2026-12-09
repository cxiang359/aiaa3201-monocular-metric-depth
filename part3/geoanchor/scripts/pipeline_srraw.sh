#!/usr/bin/env bash
# Server side of the SR-RAW blind test (PREREG_stage2 section 7): DP2 + Mode Z features on sequences as they arrive,
# then the one-time frozen evaluation.
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ~/p3_gap/env
export HF_ENDPOINT=https://hf-mirror.com
cd ~/p3_gap
C=code/part3/geoanchor
G=/data/disk1/scratch/jzhao469/geoanchor
R=/data/disk1/scratch/jzhao469/srraw_train
stage() { echo "=== $(date '+%F %T') $*"; }
stage "waiting for the first manifest"
until [ -f $G/manifests/z_srraw.json ]; do sleep 30; done
while true; do
  d=0; [ -f $R/UPLOAD_DONE ] && d=1
  python $C/precompute/mode_z_infer.py --manifest $G/manifests/z_srraw.json 2>&1 | grep -v -i warn | grep -E "FAIL|ZINFER_DONE" | tail -n 3
  python $C/precompute/mode_z_features.py --manifest $G/manifests/z_srraw.json --workers 8 | tail -n 1
  echo "$(date +%T) raw $(ls $G/z_raw | grep -c ^srraw_) geo $(ls $G/z_geo | grep -c ^srraw_) of $(python -c "import json; print(len(json.load(open('$G/manifests/z_srraw.json'))))")"
  [ $d = 1 ] && break
  sleep 60
done
stage "store + one-time evaluation"
python $C/precompute/build_z_store.py --split srraw || exit 1
python $C/run_eval_srraw.py > $G/z_srraw_test.txt 2>&1
grep -v -i warn $G/z_srraw_test.txt
stage "SRRAW_DONE"
