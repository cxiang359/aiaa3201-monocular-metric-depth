"""GeoAnchor check 4 (part3/geoanchor_checks/PREREG_0a.md): focal length from vanishing points (RGB only, no Depth
Pro 2 depth) on centre-cropped ARKitScenes dev frames; is it unbiased at 1.5x / 2x and how often does it exist?

Per frame: LSD segments (>= 0.03 diagonal; long side scaled to <= 1024 px) -> sequential RANSAC for up to 3 vanishing
points (2000 iterations, length-weighted pair sampling, inlier = angle < 1.5 deg between the segment and the
midpoint -> VP direction, score = inlier length; weighted SVD refit; stop below 8 inlier segments; seed 0) -> each pair
of finite VPs (within 20 diagonals of the centre) votes f^2 = -(v_i - c).(v_j - c) if f in [f0/3, 3 f0], weight =
min score. Per clip: structfocal.aggregate(votes, f0, span=log 3). Principal point = image centre.

    cd ~/p3_gap && env/bin/python code/part3/geoanchor_checks/check4_vanishing.py \
        --check3 ~/p3_gap/geoanchor/check3/check3.json --out ~/p3_gap/geoanchor/check4
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "structfocal"))
from structfocal import aggregate  # noqa: E402

DATA = os.path.expanduser("~/p3_data")
PACK = f"{DATA}/e0_pack"
CROPS = (1.0, 1.5, 2.0)
MAXSIDE, MINLEN, ITERS, ANG, MINSEG, MAXVP, FAR = 1024, 0.03, 2000, 1.5, 8, 3, 20.0


def segments(gray):
    lsd = cv2.createLineSegmentDetector()
    L = lsd.detect(gray)[0]
    if L is None:
        return np.zeros((0, 4))
    L = L.reshape(-1, 4).astype(np.float64)
    diag = math.hypot(*gray.shape[:2])
    return L[np.hypot(L[:, 2] - L[:, 0], L[:, 3] - L[:, 1]) >= MINLEN * diag]


def vanishing_points(L, c, diag, rng):
    """Sequential RANSAC; returns [(v (3,), score, n_inliers)] in pixel coordinates centred at c, v homogeneous."""
    p1, p2 = L[:, :2] - c, L[:, 2:] - c
    s = diag  # conditioning
    h1 = np.c_[p1 / s, np.ones(len(L))]
    h2 = np.c_[p2 / s, np.ones(len(L))]
    lines = np.cross(h1, h2)
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True) + 1e-12
    length = np.hypot(*(p2 - p1).T)
    mid = (h1 + h2) / 2
    d = (p2 - p1) / length[:, None]
    alive = np.ones(len(L), bool)
    out = []
    cos_t = math.cos(math.radians(ANG))

    def inliers(v, idx):
        # direction from the segment midpoint to v (handles v at infinity)
        to = v[:2][None] - mid[idx, :2] * v[2]
        n = np.linalg.norm(to, axis=1) + 1e-12
        cosang = np.abs((to / n[:, None] * d[idx]).sum(1))
        return idx[cosang >= cos_t]

    for _ in range(MAXVP):
        idx = np.flatnonzero(alive)
        if len(idx) < MINSEG:
            break
        w = length[idx] / length[idx].sum()
        best, best_in = None, None
        for _ in range(ITERS):
            a, b = rng.choice(idx, 2, replace=False, p=w)
            v = np.cross(lines[a], lines[b])
            if np.linalg.norm(v) < 1e-12:
                continue
            v /= np.linalg.norm(v)
            inl = inliers(v, idx)
            sc = length[inl].sum()
            if best is None or sc > best[1]:
                best, best_in = (v, sc), inl
        if best is None or len(best_in) < MINSEG:
            break
        A = lines[best_in] * length[best_in, None]
        v = np.linalg.svd(A)[2][-1]
        inl = inliers(v, idx)
        if len(inl) < MINSEG:
            v, inl = best[0], best_in
        out.append((np.array([v[0] * s, v[1] * s, v[2]]), float(length[inl].sum()), int(len(inl))))
        alive[inl] = False
    return out


def frame_votes(img_path, z, f0):
    g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    H, W = g.shape
    if z != 1.0:
        w, h = int(round(W / z)), int(round(H / z))
        x0, y0 = (W - w) // 2, (H - h) // 2
        g = g[y0:y0 + h, x0:x0 + w]
    H, W = g.shape
    sc = min(1.0, MAXSIDE / max(H, W))
    if sc < 1.0:
        g = cv2.resize(g, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA)
    h, w = g.shape
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    diag = math.hypot(w, h)
    L = segments(g)
    rng = np.random.default_rng(0)
    vps = vanishing_points(L, c, diag, rng) if len(L) >= MINSEG else []
    votes = []
    fin = [(v[:2] / v[2], sc_, n) for v, sc_, n in vps if abs(v[2]) > 1e-9 and np.linalg.norm(v[:2] / v[2]) <= FAR * diag]
    for i in range(len(fin)):
        for j in range(i + 1, len(fin)):
            f2 = -float(np.dot(fin[i][0], fin[j][0]))
            if f2 <= 0:
                continue
            f = math.sqrt(f2) / sc  # back to the crop's native pixels
            if f0 / 3 <= f <= 3 * f0:
                votes.append(dict(f=f, w=min(fin[i][1], fin[j][1]) / sc))
    return dict(n_seg=int(len(L)), n_vp=len(vps), n_finite=len(fin), votes=votes)


def run(job):
    c, z, f0, root = job
    f_gt = float(np.median([fr["K"][0] for fr in c["frames"]]))
    fr_out, allv = [], []
    for fr in c["frames"]:
        r = frame_votes(os.path.join(root, fr["rgb"]), z, f0)
        fv, _ = aggregate(r["votes"], f0, span=math.log(3))
        r["f_frame"] = fv
        fr_out.append(r)
        allv += r["votes"]
    f_vp, info = aggregate(allv, f0, span=math.log(3))
    return dict(clip=c["name"], dataset=c["dataset"], crop_factor=z, f_gt=f_gt, f0=f0, f_vp=f_vp,
                n_votes=info["n_votes"], err_pct=None if f_vp is None else 100 * (f_vp / f_gt - 1),
                frames_with_vote=int(sum(1 for r in fr_out if r["votes"])), frames=len(fr_out),
                frame_err_pct=[None if r["f_frame"] is None else 100 * (r["f_frame"] / f_gt - 1) for r in fr_out],
                n_seg_median=float(np.median([r["n_seg"] for r in fr_out])),
                n_finite_median=float(np.median([r["n_finite"] for r in fr_out])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check3", default=os.path.expanduser("~/p3_gap/geoanchor/check3/check3.json"))
    ap.add_argument("--out", default=os.path.expanduser("~/p3_gap/geoanchor/check4"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d3 = json.load(open(a.check3))
    c3 = {(r["dataset"], r["crop_factor"], r["clip"].split("_", 1)[1]): r for r in d3["clips"]}
    man = json.load(open(f"{PACK}/manifest.json"))
    jobs = []
    for c in man:
        if c["dataset"] not in ("arkit", "tum"):
            continue
        vid = c["name"].split("_", 1)[1]
        for z in CROPS:
            r3 = c3.get((c["dataset"], z, vid))
            if r3 is None:
                continue
            jobs.append((c, z, r3["f0"], DATA if c["dataset"] == "arkit" else PACK))
    with Pool(a.workers) as p:
        res = p.map(run, jobs)
    for r in res:
        r3 = c3[(r["dataset"], r["crop_factor"], r["clip"].split("_", 1)[1])]
        r["struct_err_pct"] = r3["settings"]["R0"]["err_struct_pct"]
    summ = {}
    for ds in ("arkit", "tum"):
        for z in CROPS:
            R = [r for r in res if r["dataset"] == ds and r["crop_factor"] == z]
            if not R:
                continue
            e = [r["err_pct"] for r in R if r["err_pct"] is not None]
            fe = [x for r in R for x in r["frame_err_pct"] if x is not None]
            pair = [(r["err_pct"], r["struct_err_pct"]) for r in R if r["err_pct"] is not None and r["struct_err_pct"] is not None]
            summ[f"{ds}|{z}"] = dict(
                clips=len(R), clips_with_estimate=len(e), err_median_pct=float(np.median(e)) if e else None,
                abs_err_median_pct=float(np.median(np.abs(e))) if e else None,
                frames=int(sum(r["frames"] for r in R)), frames_with_vote=int(sum(r["frames_with_vote"] for r in R)),
                frame_err_median_pct=float(np.median(fe)) if fe else None,
                frame_abs_err_median_pct=float(np.median(np.abs(fe))) if fe else None,
                struct_err_median_pct=float(np.median([r["struct_err_pct"] for r in R if r["struct_err_pct"] is not None])),
                corr_vp_struct=float(np.corrcoef(np.array(pair).T)[0, 1]) if len(pair) >= 3 else None,
                n_seg_median=float(np.median([r["n_seg_median"] for r in R])),
                n_finite_vp_median=float(np.median([r["n_finite_median"] for r in R])))
    a2 = summ["arkit|2.0"]
    crit_a = a2["err_median_pct"] is not None and abs(a2["err_median_pct"]) <= 5.0
    crit_b = a2["clips_with_estimate"] >= 12
    crit_c = a2["abs_err_median_pct"] is not None and a2["abs_err_median_pct"] <= 10.0
    verdict = dict(crit_a=bool(crit_a), crit_b=bool(crit_b), crit_c=bool(crit_c), passed=bool(crit_a and crit_b and crit_c))
    json.dump(dict(summary=summ, verdict=verdict, clips=res), open(f"{a.out}/check4.json", "w"), indent=1, default=float)
    print(f"{'group':10s} n  est  err% med  |err|% med  frames w/ vote  frame |err|%  struct err%  corr  segs  finiteVP")
    for k, v in summ.items():
        fmt = lambda x: "  n/a" if x is None else f"{x:6.1f}"
        print(f"{k:10s} {v['clips']:2d} {v['clips_with_estimate']:3d}  {fmt(v['err_median_pct'])}   "
              f"{fmt(v['abs_err_median_pct'])}     {v['frames_with_vote']:3d}/{v['frames']:3d}       "
              f"{fmt(v['frame_abs_err_median_pct'])}     {fmt(v['struct_err_median_pct'])}   "
              f"{'n/a' if v['corr_vp_struct'] is None else round(v['corr_vp_struct'], 2)}  {v['n_seg_median']:.0f}  "
              f"{v['n_finite_vp_median']:.0f}")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
