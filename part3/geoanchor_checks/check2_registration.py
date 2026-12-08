"""GeoAnchor check 2 (part3/geoanchor_checks/PREREG.md): on ordinary (un-zoomed) videos, how far from 1 is the
"zoom" that E6's SIFT + RANSAC-similarity registration measures? Camera motion towards the scene also magnifies the
image and could be mistaken for zoom.

Registration, edge acceptance and the least-squares solve are imported unchanged from e6_zoomanchor.py.
Pairs (t, t+k), k in {1, 2, 4, 8}. Normal clips: ARKitScenes dev 17, TUM fr3 dev 3, Bonn dev 3, KITTI 0005 (30
consecutive frames; every 5th of the first 150). Positive control: the ARKitScenes / TUM / Bonn clips with a
synthetic progressive zoom z_t = 2^(t/(T-1)) (centre crop, bicubic resize back to full size).

    python part3/geoanchor_checks/check2_registration.py --out results/figures/part3/geoanchor_checks/check2
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "structfocal"))
from e6_zoomanchor import register, solve  # noqa: E402

DATA = os.path.expanduser("~/p3_data")
PACK = f"{DATA}/e0_pack"
KS = (1, 2, 4, 8)
LOG105, LOG115 = float(np.log(1.05)), float(np.log(1.15))


def clips():
    out = []
    man = json.load(open(f"{PACK}/manifest.json"))
    for c in man:
        if c["dataset"] in ("arkit", "tum"):
            root = DATA if c["dataset"] == "arkit" else PACK
            out.append(dict(name=c["name"], dataset=c["dataset"], files=[os.path.join(root, f["rgb"]) for f in c["frames"]]))
    for d in sorted(glob.glob(f"{PACK}/bonn/bonn_*")):
        out.append(dict(name=os.path.basename(d), dataset="bonn", files=sorted(glob.glob(f"{d}/*.png"))))
    k = sorted(glob.glob(f"{DATA}/kitti/2011_09_26/2011_09_26_drive_0005_sync/image_02/data/*.png"))
    out.append(dict(name="kitti_0005_consecutive30", dataset="kitti", files=k[:30]))
    out.append(dict(name="kitti_0005_every5", dataset="kitti", files=k[:150:5]))
    return out


def zoomed(img, z):
    H, W = img.shape[:2]
    w, h = int(round(W / z)), int(round(H / z))
    x0, y0 = (W - w) // 2, (H - h) // 2
    return cv2.resize(img[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_CUBIC)


def run(job):
    clip, control = job
    sift, bf = cv2.SIFT_create(nfeatures=8000), cv2.BFMatcher(cv2.NORM_L2)
    T = len(clip["files"])
    zs = [2.0 ** (t / (T - 1)) if control else 1.0 for t in range(T)]
    feats = []
    for p, z in zip(clip["files"], zs):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if control:
            g = zoomed(g, z)
        feats.append(sift.detectAndCompute(g, None))
    edges, tried = {}, {k: 0 for k in KS}
    acc = {k: [] for k in KS}
    for k in KS:
        for t in range(T - k):
            tried[k] += 1
            r = register(feats[t], feats[t + k], bf)
            if r is not None:
                edges[(t, t + k)] = r["logs"]
                acc[k].append(dict(t=t, logs=r["logs"], inliers=r["inliers"], ratio=r["ratio"]))
    # same residual pruning as E6: drop edges with residual > 0.05 and re-solve once
    sol = solve(list(range(T)), edges)
    bad = [e for e, v in edges.items() if abs(sol[e[1]][0] - sol[e[0]][0] - v) > 0.05]
    for e in bad:
        edges.pop(e)
    sol = solve(list(range(T)), edges)
    comps = {}
    for t, (lam, comp) in sol.items():
        comps.setdefault(comp, []).append((t, lam))
    big = max(comps.values(), key=len)
    lam = [l for _, l in sorted(big)]
    span = float(max(lam) - min(lam)) if len(lam) > 1 else 0.0
    # true span of the synthetic zoom within the largest component
    ts = [t for t, _ in big]
    true_span = float(np.log(max(zs[t] for t in ts)) - np.log(min(zs[t] for t in ts))) if control else 0.0
    return dict(name=clip["name"], dataset=clip["dataset"], control=control, frames=T, largest_component=len(big),
                tried=tried, accepted={k: len(acc[k]) for k in KS}, edges=acc, pruned=len(bad), span=span,
                true_span=true_span, lam=[(t, l) for t, l in sorted(big)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/part3/geoanchor_checks/check2")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    C = clips()
    jobs = [(c, False) for c in C] + [(c, True) for c in C if c["dataset"] != "kitti"]
    with Pool(a.workers) as p:
        res = p.map(run, jobs)
    normal = [r for r in res if not r["control"]]
    ctrl = [r for r in res if r["control"]]
    k1 = np.abs([e["logs"] for r in normal for e in r["edges"][1]])
    crit_a = float(np.percentile(k1, 95)) <= LOG105 if len(k1) else False
    crit_b = all(r["span"] < LOG115 for r in normal)
    ctrl_ok = np.mean([abs(r["span"] - np.log(2)) <= 0.10 for r in ctrl])
    valid = bool(ctrl_ok >= 0.9)
    by_ds = {}
    for ds in ("arkit", "tum", "bonn", "kitti"):
        R = [r for r in normal if r["dataset"] == ds]
        e1 = np.abs([e["logs"] for r in R for e in r["edges"][1]])
        by_ds[ds] = dict(clips=len(R),
                         k1_accept_rate=float(sum(r["accepted"][1] for r in R) / max(1, sum(r["tried"][1] for r in R))),
                         k1_abs_logs_median=float(np.median(e1)) if len(e1) else None,
                         k1_abs_logs_p95=float(np.percentile(e1, 95)) if len(e1) else None,
                         span_median=float(np.median([r["span"] for r in R])),
                         span_max=float(np.max([r["span"] for r in R])),
                         clips_span_ge_log115=int(sum(r["span"] >= LOG115 for r in R)))
    ctrl_ds = {}
    for ds in ("arkit", "tum", "bonn"):
        R = [r for r in ctrl if r["dataset"] == ds]
        ctrl_ds[ds] = dict(clips=len(R), span_median=float(np.median([r["span"] for r in R])),
                           within_0_10_of_log2=int(sum(abs(r["span"] - np.log(2)) <= 0.10 for r in R)))
    verdict = dict(k1_p95=float(np.percentile(k1, 95)) if len(k1) else None, crit_a=bool(crit_a), crit_b=bool(crit_b),
                   control_fraction_ok=float(ctrl_ok), valid=valid, passed=bool(valid and crit_a and crit_b))
    json.dump(dict(by_dataset=by_ds, control=ctrl_ds, verdict=verdict, clips=res), open(f"{a.out}/check2.json", "w"),
              indent=1)
    for ds, s in by_ds.items():
        print(ds, s)
    for ds, s in ctrl_ds.items():
        print("control", ds, s)
    for r in normal:
        print(f"{r['name']:34s} T={r['frames']:2d} comp={r['largest_component']:2d} k1 acc {r['accepted'][1]}/{r['tried'][1]}"
              f"  span {r['span']:.3f} ({np.exp(r['span']):.3f}x)")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
