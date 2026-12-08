#!/usr/bin/env bash
# GeoAnchor stage 1b (PREREG_stage1b.md) on cv-a6000, after data/sunrgbd.py extract + manifest:
#   DP2 on SUN RGB-D (GPU) | ft cache (CPU) -> geometry (CPU, overlapping) -> stores _v2 / _a -> ft head v2 (GPU)
#   -> v2 + ablations: train, dev calibration, test / NYU evaluation.
#   bash launch.sh ga_pipe2 code/part3/geoanchor/scripts/pipeline_v2.sh
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ~/p3_gap/env
export HF_ENDPOINT=https://hf-mirror.com
set -u
cd ~/p3_gap
C=code/part3/geoanchor
G=/data/disk1/scratch/jzhao469/geoanchor
W=${WORKERS:-8}
stage() { echo "=== $(date '+%F %T') $*"; }

stage "leak check"
python -c "import json,sys; sys.path.insert(0,'$C'); from data.splits import assert_no_leak; \
assert_no_leak(json.load(open('$G/manifests/sun.json'))+json.load(open('$G/manifests/train.json'))); print('ok')" || exit 1

stage "DP2 on SUN RGB-D (background) + ft cache"
python $C/precompute/dp2_infer.py --manifest $G/manifests/sun.json > ga_inf_sun.log 2>&1 &
INF=$!
python $C/baselines/ft_focal_head.py cache --manifests sun --workers 3 > ga_ftcache_sun.log 2>&1

stage "geometry on SUN RGB-D (loops while DP2 runs)"
while true; do
  d=0; kill -0 $INF 2>/dev/null || d=1
  python $C/precompute/geo_features.py --manifest $G/manifests/sun.json --workers $W | tail -n 1
  [ $d = 1 ] && break
  sleep 60
done
wait $INF; grep -c "s/frame" ga_inf_sun.log

stage "ft head v2 (background)"
(python $C/baselines/ft_focal_head.py train --manifests train sun --out_name ft_head_v2 && \
 python $C/baselines/ft_focal_head.py predict --out_name ft_head_v2 --split dev test nyu) > ga_ft2.log 2>&1 &
FT=$!

stage "stores"
python $C/precompute/build_store.py --split train val dev --manifests train sun --suffix _v2 --workers $W || exit 1
python $C/precompute/build_store.py --split train val dev --manifests train --suffix _a --workers $W || exit 1

run() {  # run <name> <cfg>
  stage "train $1"
  [ -f $G/runs/$1/best.pt ] || python $C/train.py --cfg $2 --run $1 | grep -v "^ep .*[13579] train" || return 1
  stage "calibrate $1"
  python $C/calibrate.py --run $1 || return 1
}
run v2 $C/configs/v2.yaml
for ab in no_sun no_bound smoothl1; do run v2_$ab $C/configs/ablations_v2/$ab.yaml; done

stage "wait for ft head v2"
wait $FT; tail -n 4 ga_ft2.log
for r in v2 v2_no_sun v2_no_bound v2_smoothl1 geo_only; do
  for s in test nyu; do
    stage "eval $r $s"
    python $C/run_eval.py --run $r --split $s --workers $W > $G/runs/$r/eval_$s.txt 2>&1 || tail -n 20 $G/runs/$r/eval_$s.txt
  done
done
cat $G/runs/v2/eval_test.txt $G/runs/v2/eval_nyu.txt
stage "PIPELINE2_DONE"
