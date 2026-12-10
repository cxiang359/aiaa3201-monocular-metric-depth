"""Sanity check that the published GT focal length is right, using GT depth only (no poses).

For a candidate focal f: back-project matched pixels of frame t with GT depth and K(f), solve PnP to frame
t+k with the same K(f), and record the median reprojection error. The true focal should minimize it
(a wrong f bends the back-projected 3D structure, which no rigid motion can fully explain).

    python part3/focal_gap/check_gt_focal.py ~/p3_data/bonn_trim/rgbd_bonn_balloon2
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gap_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--K", default="bonn", choices=["bonn", "tum"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=110)
    a = ap.parse_args()
    K0 = gap_data.K_BONN if a.K == "bonn" else gap_data.K_TUM_FR1
    clip = gap_data.load_tum_format(a.seq, K0, 0, a.n, "x")
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in clip["frames"]]
    orb = cv2.ORB_create(3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    pairs = []
    for t in range(0, len(gray) - a.k, 4):
        k1, d1 = orb.detectAndCompute(gray[t], None)
        k2, d2 = orb.detectAndCompute(gray[t + a.k], None)
        if d1 is None or d2 is None:
            continue
        m = bf.match(d1, d2)
        p1 = np.array([k1[x.queryIdx].pt for x in m], np.float32)
        p2 = np.array([k2[x.trainIdx].pt for x in m], np.float32)
        z = clip["depth"][t][p1[:, 1].astype(int), p1[:, 0].astype(int)]
        ok = (z > 0.3) & (z < 8)
        if ok.sum() > 80:
            pairs.append((p1[ok], p2[ok], z[ok]))
    fs = np.arange(440, 720, 10, dtype=float)
    cx, cy = K0[0, 2], K0[1, 2]
    errs = []
    for f in fs:
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        e = []
        for p1, p2, z in pairs:
            X = np.c_[(p1[:, 0] - cx) * z / f, (p1[:, 1] - cy) * z / f, z]
            ok, rv, tv, inl = cv2.solvePnPRansac(X, p2, K, None, reprojectionError=3.0, iterationsCount=200)
            if not ok or inl is None:
                continue
            proj, _ = cv2.projectPoints(X, rv, tv, K, None)
            r = np.linalg.norm(proj[:, 0] - p2, axis=1)
            e.append(np.median(r))
        errs.append(float(np.median(e)))
    best = float(fs[int(np.argmin(errs))])
    out = {"seq": os.path.basename(a.seq.rstrip("/")), "pairs": len(pairs), "published_fx": float(K0[0, 0]),
           "best_f": best, "curve": {str(int(f)): round(e, 4) for f, e in zip(fs, errs)}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
