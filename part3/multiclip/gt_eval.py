"""Ground-truth evaluation of relative video depth on clips that have depth (Sintel, TUM RGB-D, Bonn).

All methods output affine-invariant inverse depth. Protocol of Video Depth Anything / DepthCrafter:
  * ONE scale and shift per clip, fitted by least squares in disparity space (1 / GT depth) over all
    valid pixels of all frames. A per-frame fit would hide flicker, so it is reported only as a reference.
  * aligned disparity -> depth = 1 / max(disp, 1 / d_max); AbsRel and delta1 over valid GT pixels.
Temporal check against GT (new here, no camera pose needed):
  * per-frame residual scale s_t = median(GT disparity / aligned predicted disparity) over valid pixels.
    A perfectly consistent prediction has a constant s_t. Flicker shows as frame-to-frame jumps of
    log s_t; slow drift, or a real depth change that a method wrongly removed, shows as a trend, i.e. a
    large range of log s_t.

    python part3/multiclip/gt_eval.py --clip results/raw/clips/tum_freiburg1_desk \
        --methods "DA V2-S|.../da2/depth.npz" "A3 hp15|.../p3_a_A3-hp15/depth.npz" --out .../gt_eval.json
"""
import argparse
import json

import cv2
import numpy as np

D_RANGE = {"sintel": (1e-3, 70.0),  # Sintel depth is in scene units (DepthCrafter eval caps it at 70)
            "tum": (0.1, 10.0), "bonn": (0.1, 10.0)}


def load(path):
    z = np.load(path)
    return z["depth" if "depth" in z.files else z.files[0]].astype(np.float32)


def evaluate(pred, gt, dmin, dmax):
    if pred.shape[1:] != gt.shape[1:]:
        pred = np.stack([cv2.resize(x, (gt.shape[2], gt.shape[1]), interpolation=cv2.INTER_LINEAR) for x in pred])
    valid = (gt > dmin) & (gt < dmax) & np.isfinite(gt)
    gd = np.zeros_like(gt)
    gd[valid] = 1.0 / gt[valid]
    x, y = pred[valid].astype(np.float64), gd[valid].astype(np.float64)
    A = np.array([[np.dot(x, x), x.sum()], [x.sum(), len(x)]])
    s, t = np.linalg.solve(A, np.array([np.dot(x, y), y.sum()]))

    def metrics(disp):
        dep = 1.0 / np.maximum(disp, 1.0 / dmax)
        g = gt[valid]
        p = dep[valid]
        return {"abs_rel": float(np.mean(np.abs(p - g) / g)),
                "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25))}

    out = {"global": metrics(s * pred + t), "align_scale": float(s), "align_shift": float(t)}
    # reference only: per-frame scale + shift (hides flicker)
    per = np.empty_like(pred)
    st = []
    for i in range(len(pred)):
        m = valid[i]
        if m.sum() < 1000:  # e.g. Sintel frames that are almost all beyond the 70-unit cap
            per[i] = s * pred[i] + t
            st.append(np.nan)
            continue
        xi, yi = pred[i][m].astype(np.float64), gd[i][m].astype(np.float64)
        Ai = np.array([[np.dot(xi, xi), xi.sum()], [xi.sum(), len(xi)]])
        si, ti = np.linalg.solve(Ai, np.array([np.dot(xi, yi), yi.sum()]))
        per[i] = si * pred[i] + ti
        al = s * pred[i][m] + t
        ok = al > 1e-6
        st.append(float(np.median(yi[ok] / al[ok])) if ok.sum() > 100 else np.nan)
    out["per_frame"] = metrics(per)
    ls = np.log(np.array(st))
    ls = ls[np.isfinite(ls)]
    out["gt_scale_log"] = [float(v) for v in ls]
    out["gt_scale_jump_mean_pct"] = float(100 * np.mean(np.abs(np.expm1(np.diff(ls)))))
    out["gt_scale_range_pct"] = float(100 * np.expm1(ls.max() - ls.min()))
    out["valid_px_frac"] = float(valid.mean())
    out["frames_with_few_valid_px"] = int(sum(np.isnan(v) for v in st))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", required=True, help="prepared clip dir with gt_depth.npz")
    p.add_argument("--methods", nargs="+", required=True, help="name|depth.npz")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    gt = load(f"{args.clip}/gt_depth.npz")
    src = args.clip.rstrip("/").split("/")[-1].split("_")[0]
    dmin, dmax = D_RANGE[src]
    res = {"_clip": args.clip, "_range_m": [dmin, dmax], "_frames": int(len(gt))}
    for spec in args.methods:
        name, path = spec.split("|")[:2]
        res[name] = evaluate(load(path), gt, dmin, dmax)
        r = res[name]
        print(f"{name:28s} AbsRel {r['global']['abs_rel']:.4f}  d1 {r['global']['delta1']:.3f}  "
              f"(per-frame {r['per_frame']['abs_rel']:.4f})  GT-scale jump {r['gt_scale_jump_mean_pct']:.2f}%  "
              f"range {r['gt_scale_range_pct']:.1f}%", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
