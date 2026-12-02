#!/usr/bin/env bash
# Run every prepared clip that has not been finished yet (re-runnable).
#   bash part3/multiclip/run_all.sh
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate p3depth
for C in results/raw/clips/*/; do
  C=${C%/}; n=$(basename "$C"); F=results/figures/part3/multiclip/$n
  [ -f "$F/temporal_eval/summary.json" ] && { [ ! -f "$C/gt_depth.npz" ] || [ -f "$F/gt_eval.json" ]; } && continue
  echo "START $n $(date +%T)"
  bash part3/multiclip/run_clip.sh "$C" "$F" > "$F.log" 2>&1 && echo "OK $n" || echo "FAIL $n (see $F.log)"
done
echo ALL_DONE
