#!/usr/bin/env bash
# One prepared clip through the whole Part 1b / 2b / improvement-A pipeline.
#   bash part3/multiclip/run_clip.sh results/raw/clips/<clip> results/figures/part3/multiclip/<clip>
# Improvement A is run in three settings: round 1 (shift, no high-pass), scale-only, scale-only + W=15 high-pass.
set -euo pipefail
C=$1; F=$2; name=$(basename "$C")
mkdir -p "$F"
[ -f "$C/da2/depth.npz" ] || python part1/mono_baseline/run_da2_framewise.py --frames "$C/frames.npz" --out_dir "$C/da2" --run_id "mc_${name}_da2"
[ -f "$C/vda/depth.npz" ] || python part2/video_depth/run_vda.py --frames "$C/frames.npz" --meta "$C/meta.json" --out_dir "$C/vda" --run_id "mc_${name}_vda"
cp "$C/da2/run_log.json" "$F/da2_run_log.json"; cp "$C/vda/run_log.json" "$F/vda_run_log.json"
python part3/multiclip/make_norm.py "$C" > /dev/null
cp "$C/norm_params.json" "$F/"
export P3_CLIP_DIR=$C
python part3/improve_a/run_a.py --raw_out "$C" --out "$F" --suffix=-r1 > "$F/run_a-r1.log"
python part3/improve_a/run_a.py --no_shift --raw_out "$C" --out "$F" --suffix=-so > "$F/run_a-so.log"
python part3/improve_a/run_a.py --no_shift --hp_window 15 --raw_out "$C" --out "$F" --suffix=-hp15 > "$F/run_a-hp15.log"
unset P3_CLIP_DIR
ZONES=$(python -c "import json,sys; sys.path.insert(0,'part3'); import common as Cm; n=json.load(open('$C/meta.json'))['num_frames']; print(' '.join(f'{a}-{b}' for a,b in Cm.zones_for(n)))")
D="DA V2-S (frame-wise)"
python part2/video_depth/temporal_eval.py --frames "$C/frames.npz" --norm "$C/norm_params.json" --flows farneback \
  --blend $ZONES --out "$F/temporal_eval" --methods \
  "$D|$C/da2/depth.npz" "VDA-S (video)|$C/vda/depth.npz" \
  "A3 r1|$C/p3_a_A3-r1/depth.npz|$D" "A3 scale-only|$C/p3_a_A3-so/depth.npz|$D" \
  "A2 hp15|$C/p3_a_A2-hp15/depth.npz|$D" "A3 hp15|$C/p3_a_A3-hp15/depth.npz|$D" > "$F/temporal_eval.log"
if [ -f "$C/gt_depth.npz" ]; then
  python part3/multiclip/gt_eval.py --clip "$C" --out "$F/gt_eval.json" --methods \
    "DA V2-S|$C/da2/depth.npz" "VDA-S|$C/vda/depth.npz" "A3 r1|$C/p3_a_A3-r1/depth.npz" \
    "A3 scale-only|$C/p3_a_A3-so/depth.npz" "A2 hp15|$C/p3_a_A2-hp15/depth.npz" "A3 hp15|$C/p3_a_A3-hp15/depth.npz" > "$F/gt_eval.log"
fi
# keep disk small: drop the flow cache and the A1/A2 variants not used later
rm -rf "$C/flows_farneback.npz" "$C"/p3_a_A1-* "$C/p3_a_A2-r1" "$C/p3_a_A2-so"
echo "CLIP_DONE $name"
