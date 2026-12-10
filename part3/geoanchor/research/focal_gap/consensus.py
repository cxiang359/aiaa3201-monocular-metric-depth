"""Cross-model focal consensus (no GT, no training), from the raw npz files written by gap_run.py --raw.

Per clip, each model gives one focal estimate (its own clip-level value): Depth Pro 2 video mode, and the
median of per-frame predictions for UniDepthV2 / MoGe-2. The consensus focal is the median of the models'
estimates. Each model's depth is then re-scaled to the consensus focal:
  * Depth Pro 2: exact (depth = f / (W * inverse_depth)).
  * UniDepthV2, MoGe-2: approximate (depth * f_c / f_used per frame). gap_run.py's `median_rescale_only`
    vs `median` (re-run with the focal as input) differ by < 0.003 AbsRel on Bonn, so this is close.

    python part3/focal_gap/consensus.py --raw ~/p3_gap/raw --clips bonn:balloon2 bonn:crowd2 bonn:person_tracking2 \
        --out ~/p3_gap/results_consensus
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_metrics import clip_metrics  # noqa: E402
from gap_run import load_clip  # noqa: E402

SOURCES = {  # model -> setting whose depth/focal is the model's "closed-book" video output
    "dp2-h": "video",
    "unidepthv2-l": "pred",
    "moge2-l": "pred",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/p3_data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=list(SOURCES))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    allres = []
    for spec in a.clips:
        clip = load_clip(spec, a.data)
        fx_gt = float(clip["K"][0, 0])
        raw = {}
        for m in a.models:
            z = np.load(os.path.join(a.raw, f"{m}_{clip['name']}_{SOURCES[m]}.npz"))
            raw[m] = (z["depth"].astype(np.float32), z["f"].astype(np.float32))
        f_model = {m: float(np.median(f)) for m, (_, f) in raw.items()}
        f_cons = float(np.median(list(f_model.values())))
        res = {"clip": clip["name"], "fx_gt": fx_gt, "f_model": f_model, "f_consensus": f_cons, "models": {}}
        for m, (d, f) in raw.items():
            n = len(d)
            own = clip_metrics(d, clip["depth"], f, fx_gt, 0.1, clip["dmax"])
            d_c = d * (f_cons / f)[:, None, None]
            cons = clip_metrics(d_c, clip["depth"], np.full(n, f_cons), fx_gt, 0.1, clip["dmax"])
            d_g = d * (fx_gt / f)[:, None, None]
            gt = clip_metrics(d_g, clip["depth"], np.full(n, fx_gt), fx_gt, 0.1, clip["dmax"])
            res["models"][m] = {"own": own, "consensus": cons, "gt_rescale": gt}
            print(f"{clip['name']} {m}: f_own {f_model[m]:.0f} -> f_cons {f_cons:.0f} (gt {fx_gt:.0f}) | AbsRel "
                  f"{own['abs_rel']:.4f} -> {cons['abs_rel']:.4f} (gt {gt['abs_rel']:.4f}) | d1 {own['delta1']:.3f} -> "
                  f"{cons['delta1']:.3f} | RMSE {own['rmse']:.3f} -> {cons['rmse']:.3f}", flush=True)
        allres.append(res)
    json.dump(allres, open(os.path.join(a.out, "consensus.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
