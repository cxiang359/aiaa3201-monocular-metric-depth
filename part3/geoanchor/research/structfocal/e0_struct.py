"""E0 step 3 (local): StructFocal on Depth Pro 2's own output; settings fixed in part3/structfocal-plan.md section 12.

Per clip:
  f0        Depth Pro 2's clip focal = median of its per-frame focals (the only start the method sees);
  points    depth = f0 / (W inv) back-projected with f0 and the image centre as principal point (no GT used);
  votes     same planes / pairs / weights / KDE as E1 (e1_planes.py), pairs kept if 60-90 deg at f0;
  f_struct  KDE mode; None if no informative vote (then the depth falls back to f0).
Scored against the GT focal (median of per-frame GT fx). For ARKitScenes and TUM also AbsRel / delta1 / RMSE of
metric depth on the strided grid for four focal settings: DP2 per frame, DP2 median, StructFocal (fallback f0), GT.

    python part3/structfocal/e0_struct.py --raw ~/p3_data/e0_raw --out results/figures/part3/structfocal/e0
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e1_planes  # noqa: E402
from e1_data import ROOT  # noqa: E402
from structfocal import aggregate  # noqa: E402

DMAX = dict(arkit=8.0, tum=5.0, eth3d=50.0, bonn=10.0)
DMIN = dict(arkit=0.1, tum=0.3, eth3d=0.3, bonn=0.1)
_ETH = {}


def eth3d_gt(scene, key, K, full, stride=4):
    """ETH3D GT depth on the undistorted, 1/4-scaled pack image: back-project the distorted GT depth through
    THIN_PRISM_FISHEYE (as in E1), project with the scaled undistorted pinhole K, keep the nearest point per pixel."""
    from e1_data import _tpf_rays
    d = f"{ROOT}/eth3d/{scene}"
    if scene not in _ETH:
        cams, cam_of = {}, {}
        for l in open(f"{d}/dslr_calibration_jpg/cameras.txt"):
            if not l.startswith("#") and l.strip():
                p = l.split()
                cams[p[0]] = (int(p[2]), int(p[3]), np.array([float(x) for x in p[4:]]))
        lines = [l for l in open(f"{d}/dslr_calibration_jpg/images.txt") if not l.startswith("#")]
        for l in lines[::2]:
            p = l.split()
            if len(p) >= 10:
                cam_of[os.path.basename(p[9])] = p[8]
        _ETH[scene] = (cams, cam_of, {})
    cams, cam_of, rays = _ETH[scene]
    c = cam_of[os.path.basename(key)]
    W0, H0, prm = cams[c]
    if c not in rays:
        rays[c] = _tpf_rays(W0, H0, prm, stride)
    x, y = rays[c]
    z = np.fromfile(f"{d}/ground_truth_depth/dslr_images/{os.path.basename(key)}", dtype=np.float32).reshape(H0, W0)
    z = z[::stride, ::stride].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.1) & (z < 200)
    fx, fy, cx, cy = K
    u = np.round(fx * x[ok] + cx).astype(int)
    v = np.round(fy * y[ok] + cy).astype(int)
    zz = z[ok]
    W, H = full
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, zz = u[m], v[m], zz[m]
    o = np.argsort(-zz)  # write far first so the nearest point wins
    out = np.zeros((H, W))
    out[v[o], u[o]] = zz[o]
    return out


def struct_focal(inv, s, W, H, f0, min_sens=20.0):
    v, u = np.mgrid[0:inv.shape[1], 0:inv.shape[2]].astype(np.float64) * s
    cx, cy = (W - 1) / 2, (H - 1) / 2
    rows = []
    for x in inv:
        z = f0 / (W * np.maximum(x.astype(np.float64), 1e-8))
        ok = np.isfinite(z) & (x > 0) & (z > 0.1) & (z < 60)
        P = np.stack([(u[ok] - cx) * z[ok] / f0, (v[ok] - cy) * z[ok] / f0, z[ok]], 1)
        pl = e1_planes.frame_planes(P, f0, f0)
        rows += e1_planes.pairs_from_planes(pl, f0, [f0])
    votes = [dict(f=r["f"], w=r["sens"] ** 2 * np.sqrt(r["frac"][0] * r["frac"][1]) / 1e4) for r in rows
             if r["f"] is not None and r["sens"] is not None and r["sens"] >= min_sens
             and r["ang_f0"][str(f0)] >= 60 and 0.5 * f0 <= r["f"] <= 2 * f0]
    f, info = aggregate(votes, f0)
    ortho = [r["ang_gt"] for r in rows if r["ang_gt"] >= 70]  # here "gt" = at f0 (DP2's own focal)
    return f, dict(n_votes=info["n_votes"], fwhm_pct=info.get("fwhm_pct"), share5=info.get("share_5pct"),
                   pairs=len(rows), ortho_median_at_f0=float(np.median(ortho)) if ortho else None)


def gt_depth(ds, name, keys, s, vid=None, crop=None, frames=None, sub="arkit"):
    out = []
    for i, k in enumerate(keys):
        if ds == "eth3d":
            fr = frames[i]
            x0, y0 = fr["crop"][:2] if "crop" in fr else (0, 0)
            Kf = [fr["K"][0], fr["K"][1], fr["K"][2] + x0, fr["K"][3] + y0]  # back to full-image coordinates
            z = eth3d_gt(vid or name[6:], k, Kf, fr.get("full"))
            crop = fr.get("crop")
            if crop is not None:
                x0, y0, cw, ch = crop
                z = z[y0:y0 + ch, x0:x0 + cw]
        elif ds == "arkit":
            p = f"{ROOT}/{sub}/{vid or name[6:]}/highres_depth/{k}.png"
            z = cv2.imread(p, cv2.IMREAD_UNCHANGED) / 1000.0
            if crop is not None:
                x0, y0, cw, ch = crop
                z = z[y0:y0 + ch, x0:x0 + cw]
        else:
            p = (f"{ROOT}/bonn/rgbd_bonn_{vid}/depth/{k}.png" if ds == "bonn"
                 else f"{ROOT}/tum/rgbd_dataset_{vid or name[4:]}/depth/{k}.png")
            z = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            # a GT frame missing from the local copy (Bonn crowd2: 5 of 900) scores no pixels for every setting
            z = np.zeros((480, 640)) if z is None else z / 5000.0
            if crop is not None:
                x0, y0, cw, ch = crop
                z = z[y0:y0 + ch, x0:x0 + cw]
        out.append(z[::s, ::s])
    h, w = min(x.shape[0] for x in out), min(x.shape[1] for x in out)
    return np.stack([x[:h, :w] for x in out])


def depth_metrics(pred, gt, dmin, dmax):
    m = (gt > dmin) & (gt < dmax) & np.isfinite(pred) & (pred > 0)
    p, g = np.clip(pred[m], dmin, dmax), gt[m]  # standard clamp of predictions to the evaluation range
    r = np.maximum(p / g, g / p)
    return dict(abs_rel=float(np.mean(np.abs(p - g) / g)), delta1=float(np.mean(r < 1.25)),
                rmse=float(np.sqrt(np.mean((p - g) ** 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.expanduser("~/p3_data/e0_raw"))
    ap.add_argument("--pack", default=os.path.expanduser("~/p3_data/e0_pack"))
    ap.add_argument("--model", default="depthpro2-h")
    ap.add_argument("--out", default="results/figures/part3/structfocal/e0")
    ap.add_argument("--manifest", default="manifest.json")
    ap.add_argument("--tag", default="")
    ap.add_argument("--prefix", default="", help="only npz whose clip name starts with this (e.g. arkitc)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = {c["name"]: c for c in json.load(open(f"{a.pack}/{a.manifest}"))}
    res = []
    for p in sorted(glob.glob(f"{a.raw}/{a.model}_{a.prefix}*.npz")):
        name = os.path.basename(p)[len(a.model) + 1:-4]
        if name not in man:
            continue
        c = man[name]
        ds = c["dataset"]
        z = np.load(p)
        inv, fp, s, W, H = z["inv"], z["f"], int(z["stride"]), int(z["W"]), int(z["H"])
        f_gt = float(np.median([fr["K"][0] for fr in c["frames"]]))
        f0 = float(np.median(fp))
        e1_planes.RNG = np.random.default_rng(0)
        fs, info = struct_focal(inv, s, W, H, f0)
        row = dict(clip=name, dataset=ds, crop_factor=c.get("crop_factor", 1.0), frames=len(fp), f_gt=f_gt, f_dp2_median=f0,
                   err_dp2_pct=100 * (f0 / f_gt - 1),
                   err_dp2_frame_median_abs_pct=float(np.median(np.abs(fp / f_gt - 1)) * 100),
                   f_struct=fs, err_struct_pct=None if fs is None else 100 * (fs / f_gt - 1), **info)
        if ds in DMAX and (ds != "eth3d" or "full" in c["frames"][0]):  # E0 ETH3D: focal only
            fmap = {str(f["key"]): f for f in c["frames"]}
            ks = [str(k) for k in z["keys"]]
            g = gt_depth(ds, name, ks, s, c.get("vid"), c["frames"][0].get("crop"), [fmap[k] for k in ks],
                         c.get("sub", "arkit"))
            g = g[:, :inv.shape[1], :inv.shape[2]]
            f_use = fs if fs is not None else f0
            settings = dict(dp2_frame=fp, dp2_median=np.full(len(fp), f0), struct=np.full(len(fp), f_use),
                            gt=np.full(len(fp), f_gt))
            row["depth"] = {k: depth_metrics(f[:, None, None] / (W * np.maximum(inv, 1e-8)), g, DMIN[ds], DMAX[ds])
                            for k, f in settings.items()}
        res.append(row)
        d = row.get("depth", {})
        print(f"{name:38s} gt {f_gt:7.1f} dp2 {f0:7.1f} ({row['err_dp2_pct']:+5.1f}%)  struct "
              + (f"{fs:7.1f} ({row['err_struct_pct']:+5.1f}%)" if fs else "   none        ")
              + f" votes {info['n_votes']:3d} share5 {info['share5'] if info['share5'] is None else round(info['share5'], 2)}"
              + ("  AbsRel " + " / ".join(f"{k} {v['abs_rel']:.3f}" for k, v in d.items()) if d else ""), flush=True)
    json.dump(res, open(f"{a.out}/{a.tag or ('e3' if a.prefix else 'e0')}_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
