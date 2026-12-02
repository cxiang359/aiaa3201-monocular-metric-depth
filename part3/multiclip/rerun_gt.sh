#!/usr/bin/env bash
# Re-run only the ground-truth evaluation of already processed clips (e.g. after a GT fix).
#   bash part3/multiclip/rerun_gt.sh sintel_alley_2 sintel_bamboo_2 ...
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate p3depth
for n in "$@"; do
  C=results/raw/clips/$n; F=results/figures/part3/multiclip/$n
  python part3/multiclip/gt_eval.py --clip "$C" --out "$F/gt_eval.json" --methods \
    "DA V2-S|$C/da2/depth.npz" "VDA-S|$C/vda/depth.npz" "A3 r1|$C/p3_a_A3-r1/depth.npz" \
    "A3 scale-only|$C/p3_a_A3-so/depth.npz" "A2 hp15|$C/p3_a_A2-hp15/depth.npz" "A3 hp15|$C/p3_a_A3-hp15/depth.npz" > "$F/gt_eval.log"
  echo "== $n"; cat "$F/gt_eval.log"
done
