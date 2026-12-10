"""Mode Z features per sequence (server, CPU, multiprocess). Plan sections 3.2, 3.3, 6.1, 6.2.

Absolute anchors per frame, as log normalised focal log(f / W) with a validity mask (K = 4):
  A_dp2     DP2 FoV network, per frame (always valid)
  A_ft2     frozen fine-tuned FoV head v2 (stage 1b), per frame
  A_struct  StructFocal on this frame's video-mode inverse depth, f0 = A_dp2 of the frame, wide vote range
  A_vp      vanishing points on the RGB frame, f0 = A_dp2 of the frame
Frame statistics: vote counts / peak width / share, plane statistics (geo.struct.FSTATS), VP segment counts.
Edges: every frame pair registered with E6's frozen SIFT / RANSAC (geo.register), log zoom + quality statistics.
Labels (gt_log_phi, zoom) are stored separately and never enter a model's forward pass.

    env/bin/python code/part3/geoanchor/precompute/mode_z_features.py --manifest <z_dev.json> --workers 8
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
sys.path.insert(0, os.path.dirname(HERE))
from geo.register import all_pairs  # noqa: E402
from geo.struct import clip_struct  # noqa: E402
from geo.vanishing import vp_votes  # noqa: E402
from paths import GA  # noqa: E402

from structfocal import aggregate  # noqa: E402  (on sys.path via geo._legacy)

SPAN = math.log(3)
ANCHORS = ("dp2", "ft2", "struct", "vp")
FRAME_STATS = ("s_nv", "s_wsum", "s_fwhm", "s_share", "n_planes", "plane_frac", "res_med", "res_p90", "valid_frac",
               "v_nv", "v_fwhm", "v_share", "n_seg", "n_vp", "n_fin")
EDGE_STATS = ("logs", "inliers", "ratio", "resid", "rot", "cover", "shift")


def mode(votes, f0):
    if not len(votes):
        return None, None
    f, info = aggregate([dict(f=f, w=w) for f, w in votes], f0, span=SPAN)
    return f, info


def one(job):
    c, raw, dst = job
    if os.path.exists(dst):
        return c["name"], "skip"
    try:
        from precompute.dp2_infer import load_frames
        z = np.load(raw)
        inv, s, W, H = z["inv_video"], int(z["stride"]), int(z["W"]), int(z["H"])
        f_dp2, f_ft2 = z["f_frame"], z["f_ft2"]
        T = len(f_dp2)
        imgs = load_frames(c)
        anchors = np.full((T, 4), np.nan)
        stats = np.zeros((T, len(FRAME_STATS)))
        for t in range(T):
            f0 = float(f_dp2[t])
            anchors[t, 0], anchors[t, 1] = math.log(f0 / W), math.log(float(f_ft2[t]) / W)
            st = clip_struct(inv[t:t + 1], s, W, H, f0)
            sv = [(f, w) for _, f, w in st["votes"]]
            fs, si = mode(sv, f0)
            if fs is not None:
                anchors[t, 2] = math.log(fs / W)
            vv, vn = vp_votes(imgs[t], f0)
            fv, vi = mode(vv, f0)
            if fv is not None:
                anchors[t, 3] = math.log(fv / W)
            p = st["fstats"][0]
            stats[t] = [math.log1p(si["n_votes"]) if si else 0, math.log1p(si["w_sum"]) if si else 0,
                        si["fwhm_pct"] / 100 if si else 0, si["share_5pct"] if si else 0,
                        p[0], p[1], np.nan_to_num(p[2]) * 10, np.nan_to_num(p[3]) * 10, p[6],
                        math.log1p(vi["n_votes"]) if vi else 0, vi["fwhm_pct"] / 100 if vi else 0,
                        vi["share_5pct"] if vi else 0, math.log1p(vn[0]), vn[1], vn[2]]
        grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in imgs]
        pairs, tried = all_pairs(grays)
        e_idx = np.array([(i, j) for i, j, _ in pairs], np.int64).reshape(-1, 2)
        e_st = np.array([[r[k] for k in EDGE_STATS] for _, _, r in pairs], np.float64).reshape(-1, len(EDGE_STATS))
        gt = np.array([math.log(f["K"][0] / W) for f in c["frames"]])
        np.savez_compressed(dst[:-4] + ".tmp.npz", anchors=anchors, stats=stats, edge_index=e_idx, edge_stats=e_st,
                            edges_tried=tried, gt_log_phi=gt, zooms=np.array(c["zooms"]), W=W, H=H,
                            f_video=z["f_video"], f_frame=f_dp2, f_ft2=f_ft2)
        os.replace(dst[:-4] + ".tmp.npz", dst)
        return c["name"], f"ok edges {len(pairs)}/{tried}"
    except Exception as e:  # noqa: BLE001
        return c["name"], f"FAIL {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--raw", default=f"{GA}/z_raw")
    ap.add_argument("--out", default=f"{GA}/z_geo")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seqs = [c for m in a.manifest for c in json.load(open(m))]
    jobs = [(c, f"{a.raw}/{c['name']}.npz", f"{a.out}/{c['name']}.npz") for c in seqs
            if os.path.exists(f"{a.raw}/{c['name']}.npz") and not os.path.exists(f"{a.out}/{c['name']}.npz")]
    print(f"{len(jobs)} of {len(seqs)} sequences to process", flush=True)
    bad = 0
    with Pool(a.workers) as p:
        for k, (n, st) in enumerate(p.imap_unordered(one, jobs, chunksize=1)):
            bad += st.startswith("FAIL")
            if k % 50 == 0 or st.startswith("FAIL"):
                print(f"{k + 1}/{len(jobs)} {n} {st}", flush=True)
    print(f"ZGEO_DONE failures={bad}", flush=True)


if __name__ == "__main__":
    main()
