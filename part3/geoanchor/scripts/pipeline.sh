#!/usr/bin/env bash
# GeoAnchor stage 1 on cv-a6000, after precompute/dp2_infer.py was launched as ~/p3_gap/ga_inf (run_infer.sh):
#   geometry features (CPU, overlapping with the GPU pass) -> feature store -> train -> dev calibration -> test / NYU
#   evaluation -> ablations. Every step skips work that already exists.
#   bash launch.sh ga_pipe code/part3/geoanchor/scripts/pipeline.sh
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ~/p3_gap/env
set -u
cd ~/p3_gap
C=code/part3/geoanchor
G=/data/disk1/scratch/jzhao469/geoanchor
W=${WORKERS:-8}
infer_done() { [ "$(grep -c INFER_DONE ga_inf.log)" -ge 4 ]; }
stage() { echo "=== $(date '+%F %T') $*"; }

stage "geo: wait for test + NYU DP2 caches"
until grep -q "NYU 2.0x" ga_inf.log || infer_done; do sleep 30; done
python $C/precompute/geo_features.py --manifest $G/manifests/test.json --nyu --workers $W || exit 1

stage "geo: train (loops while the GPU pass is still producing clips)"
while true; do
  d=0; infer_done && d=1
  python $C/precompute/geo_features.py --manifest $G/manifests/train.json --workers $W | grep -v "^\s*$" | tail -n 2
  [ $d = 1 ] && break
  sleep 60
done

stage "store"
python $C/precompute/build_store.py --split train val test nyu --workers $W || exit 1

run() {  # run <name> <cfg>
  stage "train $1"
  [ -f $G/runs/$1/best.pt ] || python $C/train.py --cfg $2 --run $1 || return 1
  stage "calibrate $1"
  python $C/calibrate.py --run $1 || return 1
  for s in test nyu; do
    stage "eval $1 $s"
    python $C/run_eval.py --run $1 --split $s --workers $W > $G/runs/$1/eval_$s.txt 2>&1 || { tail -n 20 $G/runs/$1/eval_$s.txt; return 1; }
    cat $G/runs/$1/eval_$s.txt
  done
}
for r in geo_only min_s0; do run $r $C/configs/$([ $r = geo_only ] && echo geo_only || echo min).yaml; done
for ab in no_vp no_shape_err no_over no_noharm init_struct pool_mean no_geo; do
  run ab_$ab $C/configs/ablations/$ab.yaml
done
stage "PIPELINE_DONE"
