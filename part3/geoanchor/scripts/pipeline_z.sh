#!/usr/bin/env bash
# GeoAnchor Mode Z (stage 2, PREREG_stage2.md) end to end on cv-a6000. Every step resumes / skips finished work.
#   GPU: DP2 on dev (+single) -> test (+single) -> val -> train            (background chain)
#   CPU: features as caches appear -> dev store -> oracle, B3, TF selection -> train/val stores -> Z-L1/L2/L3
#        -> dev calibration + final choice -> (Bonn test windows added) -> test store, B3 -> final test -> V regression
#   bash launch.sh gz_pipe code/part3/geoanchor/scripts/pipeline_z.sh
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ~/p3_gap/env
export HF_ENDPOINT=https://hf-mirror.com
set -u
cd ~/p3_gap
C=code/part3/geoanchor
G=/data/disk1/scratch/jzhao469/geoanchor
M=$G/manifests
W=${WORKERS:-8}
stage() { echo "=== $(date '+%F %T') $*"; }
infer_done() { [ "$(grep -c ZINFER_DONE gz_inf.log 2>/dev/null)" -ge "$1" ]; }

stage "GPU chain"
cat > $G/run_zinfer.sh <<EOF
#!/usr/bin/env bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate ~/p3_gap/env
export HF_ENDPOINT=https://hf-mirror.com
cd ~/p3_gap
P="python $C/precompute/mode_z_infer.py"
\$P --manifest $M/z_dev.json --single && \$P --manifest $M/z_test.json --single && \$P --manifest $M/z_val.json && \$P --manifest $M/z_train.json
EOF
chmod +x $G/run_zinfer.sh
rm -f gz_inf.pid; bash launch.sh gz_inf $G/run_zinfer.sh

stage "dev features"
until infer_done 1; do sleep 30; done
python $C/precompute/mode_z_features.py --manifest $M/z_dev.json --workers $W | tail -n 2
python $C/precompute/build_z_store.py --split dev || exit 1

stage "Phase 0 oracle (dev)"
python $C/run_eval_z.py --experiment oracle --split dev --workers $W > $G/z_oracle_dev.txt 2>&1; cat $G/z_oracle_dev.txt
stage "B3 on dev"
python $C/precompute/z_to_v.py --split dev --workers $W | tail -n 2
stage "Phase 3 TF selection (dev)"
python $C/run_eval_z.py --experiment tf --split dev || exit 1

stage "train / val features (loops while DP2 runs)"
while true; do
  d=0; infer_done 4 && d=1
  python $C/precompute/mode_z_features.py --manifest $M/z_test.json $M/z_val.json $M/z_train.json --workers $W | tail -n 1
  [ $d = 1 ] && break
  sleep 60
done
python $C/precompute/mode_z_features.py --manifest $M/z_test.json $M/z_val.json $M/z_train.json --workers $W | tail -n 1
python $C/precompute/build_z_store.py --split train val || exit 1

stage "Phase 4 learned Mode Z"
python $C/train_z.py --level 1 --run z_l1_s0 --seed 0
python $C/train_z.py --level 2 --run z_l2_s0 --seed 0
python $C/train_z.py --level 3 --run z_l3_s0 --seed 0 --init z_l2_s0

stage "Phase 5 calibration + final choice (dev)"
python $C/calibrate_z.py --runs z_l1_s0 z_l2_s0 z_l3_s0 || exit 1
python $C/run_eval_z.py --experiment final --split dev --runs z_l1_s0 z_l2_s0 z_l3_s0 --workers $W > $G/z_final_dev.txt 2>&1
tail -n 40 $G/z_final_dev.txt

stage "Phase 6 test: add the downloaded Bonn windows (deterministic regeneration), DP2, features"
cp $M/z_test.json $M/z_test_before_bonn.json
python $C/data/make_zoom_manifest.py --size main | tail -n 1
python - <<PY
import json
a = {c["name"]: c for c in json.load(open("$M/z_test_before_bonn.json"))}
b = {c["name"]: c for c in json.load(open("$M/z_test.json"))}
same = all(json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True) for k in a)
print("test PZ-A / PZ-D unchanged by regeneration:", same, "| added:", sorted(set(b) - set(a))[:3], len(set(b) - set(a)))
assert same and set(a) <= set(b)
PY
python $C/precompute/mode_z_infer.py --manifest $M/z_test.json --single | tail -n 1
python $C/precompute/mode_z_features.py --manifest $M/z_test.json --workers $W | tail -n 1
python $C/precompute/build_z_store.py --split test || exit 1
python $C/precompute/z_to_v.py --split test --workers $W | tail -n 2
stage "final test (once)"
python $C/run_eval_z.py --experiment final --split test --runs z_l1_s0 z_l2_s0 z_l3_s0 --workers $W > $G/z_final_test.txt 2>&1
cat $G/z_final_test.txt

stage "ZV8: Mode V regression (stage 1b v2 on E2 test)"
python $C/run_eval.py --run v2 --split test --workers $W > $G/z_v_regression.txt 2>&1
python - <<PY
import json
new = json.load(open("$G/runs/v2/eval_test.json"))
print("V v2 E2 pooled:", {k: round(v, 6) for k, v in new["pooled"]["ga"].items()})
PY
stage "PIPELINE_Z_DONE"
