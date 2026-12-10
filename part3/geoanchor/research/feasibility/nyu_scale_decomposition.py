"""How much of the NYU error of UniDepthV2-S is per-image scale, focal length, or boundaries?

Uses only the teammate's per-image metadata (branch part1a-2a,
part2/metric_depth/results/nyu_gpu_resolution_v1/selected_{train,test}/metadata.csv); no predictions needed.

    git show origin/part1a-2a:part2/metric_depth/results/nyu_gpu_resolution_v1/selected_train/metadata.csv > /tmp/train.csv
    git show origin/part1a-2a:part2/metric_depth/results/nyu_gpu_resolution_v1/selected_test/metadata.csv > /tmp/test.csv
    python part3/feasibility/nyu_scale_decomposition.py /tmp/train.csv /tmp/test.csv --out results/figures/part3/feasibility/nyu_scale_decomposition.json

Per-image scale error r = median(raw prediction / GT). "Focal-aware calibration" fits
log r = beta * log(fx_pred / fx_NYU) + c on the 795 development images only, then predicts r for each
test image from the model's own predicted focal length (RGB-only, no test ground truth).
Numbers are about the spread of r, not AbsRel: the real effect on AbsRel must be measured on pixels.
"""
import argparse
import csv
import json

import numpy as np

FX_NYU = 518.8579  # NYU Kinect RGB focal length in the 480x640 frame


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    col = lambda k: np.array([float(r[k]) for r in rows])
    return {k: col(k) for k in ["absrel", "median_raw_pred_gt_ratio", "fx_px", "boundary_band_absrel",
                                "non_boundary_absrel", "boundary_band_fraction"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_csv")
    ap.add_argument("test_csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tr, te = load(a.train_csv), load(a.test_csv)
    lr_tr, lr_te = np.log(tr["median_raw_pred_gt_ratio"]), np.log(te["median_raw_pred_gt_ratio"])
    lf_tr, lf_te = np.log(tr["fx_px"] / FX_NYU), np.log(te["fx_px"] / FX_NYU)

    beta, c = np.linalg.lstsq(np.c_[lf_tr, np.ones_like(lf_tr)], lr_tr, rcond=None)[0]
    variants = {"raw": lr_te, "global_calibration": lr_te - lr_tr.mean(),
                "focal_aware_calibration": lr_te - (beta * lf_te + c)}
    off = np.log(1.1)
    out = {"test_images": int(len(lr_te)),
           "mean_absrel": float(te["absrel"].mean()),
           "corr_abs_log_scale_vs_absrel": float(np.corrcoef(np.abs(lr_te), te["absrel"])[0, 1]),
           "corr_log_scale_vs_log_focal": float(np.corrcoef(lr_te, lf_te)[0, 1]),
           "predicted_fx_median": float(np.median(te["fx_px"])),
           "focal_fit_on_dev": {"beta": float(beta), "c": float(c)},
           "scale_spread": {k: {"log_std": float(v.std()), "bias": float(v.mean()),
                                "frac_off_by_10pct": float((np.abs(v) > off).mean())} for k, v in variants.items()},
           "absrel_by_scale_error": {}}
    for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, 9)]:
        m = (np.abs(lr_te) >= lo) & (np.abs(lr_te) < hi)
        out["absrel_by_scale_error"][f"|log r| {lo}-{hi}"] = {"images": int(m.sum()), "mean_absrel": float(te["absrel"][m].mean())}
    b, nb, bf = te["boundary_band_absrel"], te["non_boundary_absrel"], te["boundary_band_fraction"]
    ok = np.isfinite(b)
    out["boundary"] = {"pixel_fraction": float(bf.mean()), "absrel_band": float(np.nanmean(b)),
                       "absrel_non_band": float(np.nanmean(nb)),
                       "share_of_error_in_band": float((bf * b)[ok].sum() / (bf * b + (1 - bf) * nb)[ok].sum())}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
