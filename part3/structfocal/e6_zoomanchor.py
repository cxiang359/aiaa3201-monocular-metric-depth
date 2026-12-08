"""E6 ZoomAnchor (part3/structfocal-plan.md section 20): anchor telephoto frames to the widest frame of a zoom
sequence via image registration. All parameters frozen in section 20; no EXIF, file order or GT used by the method.

Per sequence: pairwise SIFT + ratio 0.75 + RANSAC similarity (3 px) -> relative zoom s_ij (edge kept if >= 30
inliers, inlier ratio >= 0.25, 1/12 <= s <= 12); least-squares log zoom per connected component, drop edges with
residual > 0.05 and re-solve once; anchor = widest frame keeps Depth Pro 2's focal; frames zoomed >= 1.2x relative
to the anchor get f = f_anchor * zoom, all others keep Depth Pro 2's focal.

    python part3/structfocal/e6_zoomanchor.py
"""
import itertools
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = "results/figures/part3/structfocal"
PACK = os.path.expanduser("~/p3_data/e0_pack")
RATIO, RANSAC_PX, MIN_INL, MIN_INL_RATIO, SMAX, RESID, GATE = 0.75, 3.0, 30, 0.25, 12.0, 0.05, 1.2
BINS = (("short <50mm", 0, 50), ("mid 50-99mm", 50, 100), ("long >=100mm", 100, 1e9), ("pooled", 0, 1e9))


def features(path, sift):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return sift.detectAndCompute(g, None)


def register(fa, fb, bf):
    """log zoom of b relative to a (> 0: b is zoomed in), or None."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < MIN_INL or len(kb) < MIN_INL:
        return None
    m = [p[0] for p in bf.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(m) < MIN_INL:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    A, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX,
                                         maxIters=5000, confidence=0.999)
    if A is None:
        return None
    n = int(inl.sum())
    s = float(np.hypot(A[0, 0], A[1, 0]))  # maps a -> b: s > 1 means b shows a magnified view
    if n < MIN_INL or n / len(m) < MIN_INL_RATIO or not (1 / SMAX <= s <= SMAX):
        return None
    return dict(logs=float(np.log(s)), inliers=n, ratio=n / len(m))


def solve(nodes, edges):
    """Least-squares log zoom per connected component (component's first node fixed to 0)."""
    adj = {i: set() for i in nodes}
    for (i, j) in edges:
        adj[i].add(j)
        adj[j].add(i)
    comp, seen = [], set()
    for i in nodes:
        if i in seen:
            continue
        stack, c = [i], []
        seen.add(i)
        while stack:
            u = stack.pop()
            c.append(u)
            for v in adj[u] - seen:
                seen.add(v)
                stack.append(v)
        comp.append(c)
    l = {}
    for c in comp:
        idx = {u: k for k, u in enumerate(c)}
        E = [(i, j, e) for (i, j), e in edges.items() if i in idx]
        if not E:
            l[c[0]] = (0.0, tuple(c))
            continue
        M = np.zeros((len(E) + 1, len(c)))
        b = np.zeros(len(E) + 1)
        for r, (i, j, e) in enumerate(E):
            M[r, idx[j]], M[r, idx[i]], b[r] = 1, -1, e
        M[-1, 0] = 1  # gauge
        x = np.linalg.lstsq(M, b, rcond=None)[0]
        for u in c:
            l[u] = (float(x[idx[u]]), tuple(c))
    return l


def main():
    os.makedirs(f"{RES}/e6", exist_ok=True)
    man = json.load(open(f"{PACK}/manifest_e4.json"))
    ev = {x["clip"]: x for x in json.load(open(f"{RES}/e4/e4_eval.json"))["images"]}
    e5 = {x["clip"]: x for x in json.load(open(f"{RES}/e5/e5_summary.json"))["e4_rows"]}
    e5p = json.load(open(f"{RES}/e5/e5_posthoc.json"))
    seqs = {}
    for c in man:
        seqs.setdefault(c["seq"], []).append(c)
    sift, bf = cv2.SIFT_create(nfeatures=8000), cv2.BFMatcher(cv2.NORM_L2)
    rows, edge_stats = [], dict(tried=0, accepted=0, dropped_resid=0)
    for sq, cs in sorted(seqs.items()):
        names = [c["name"] for c in cs]
        F = {c["name"]: features(f"{PACK}/{c['frames'][0]['rgb']}", sift) for c in cs}
        edges = {}
        for a, b in itertools.combinations(names, 2):
            edge_stats["tried"] += 1
            r = register(F[a], F[b], bf)
            if r is not None:
                edges[(a, b)] = r["logs"]
        edge_stats["accepted"] += len(edges)
        l = solve(names, edges)
        bad = [k for k, e in edges.items() if abs(e - (l[k[1]][0] - l[k[0]][0])) > RESID]
        if bad:
            edge_stats["dropped_resid"] += len(bad)
            for k in bad:
                edges.pop(k)
            l = solve(names, edges)
        for n in names:
            lz, comp = l[n]
            anchor = min(comp, key=lambda u: l[u][0])
            zoom = float(np.exp(lz - l[anchor][0]))
            x = ev[n]
            f_dp2, f_gt = x["f_dp2_median"], x["f_gt"]
            f_anchor = ev[anchor]["f_dp2_median"]
            adopt = len(comp) > 1 and zoom >= GATE
            f_za = f_anchor * zoom if adopt else f_dp2
            true_zoom = f_gt / ev[anchor]["f_gt"]  # diagnostic only
            rows.append(dict(clip=n, seq=sq, focal_mm=x["focal_mm"], f_gt=f_gt, anchor=anchor, comp_size=len(comp),
                             zoom=zoom, zoom_err_pct=100 * (zoom / true_zoom - 1), adopted=adopt,
                             anchor_err_pct=100 * (f_anchor / ev[anchor]["f_gt"] - 1),
                             err_pct=dict(dp2=100 * x["e_dp2"], ours=100 * x["e_gated"], fu=e5[n]["err_pct"]["fu"],
                                          za=100 * (f_za / f_gt - 1))))
        print(f"seq {sq}: {len(edges)}/{len(names) * (len(names) - 1) // 2} edges, "
              + " ".join(f"{r['focal_mm']}mm:{r['err_pct']['dp2']:+.0f}->{r['err_pct']['za']:+.0f}"
                         for r in rows[-len(names):]), flush=True)
    ks = ("dp2", "ours", "fu", "za")
    out = dict(params=dict(ratio=RATIO, ransac_px=RANSAC_PX, min_inliers=MIN_INL, min_inlier_ratio=MIN_INL_RATIO,
                           smax=SMAX, resid=RESID, gate=GATE), edges=edge_stats, groups={}, verdict={})
    print(f"\nedges {edge_stats}")
    for name, lo, hi in BINS:
        R = [x for x in rows if lo <= x["focal_mm"] < hi]
        g = dict(n=len(R), adopted=int(sum(x["adopted"] for x in R)),
                 zoom_abs_err_median_pct=float(np.median([abs(x["zoom_err_pct"]) for x in R if x["adopted"]] or [np.nan])),
                 **{k: dict(abs_median=float(np.median([abs(x["err_pct"][k]) for x in R])),
                            signed_median=float(np.median([x["err_pct"][k] for x in R])),
                            over25=float(np.mean([abs(x["err_pct"][k]) > 25 for x in R]))) for k in ks})
        g["fu_xfit_abs_median"] = e5p["srraw"][name]["fu_xfit"]["abs_median"]
        out["groups"][name] = g
        print(f"{name:13s} n={g['n']:3d} adopted {g['adopted']:3d}  zoom-meas err {g['zoom_abs_err_median_pct']:.2f}%  "
              + " ".join(f"{k} {g[k]['abs_median']:5.1f} ({g[k]['signed_median']:+5.1f}, >25% {g[k]['over25']:.2f})" for k in ks)
              + f"  fu_xfit {g['fu_xfit_abs_median']:.1f}")
    G = out["groups"]
    c1 = all(round(G[b]["za"]["abs_median"], 1) <= round(G[b]["dp2"]["abs_median"], 1) for b, *_ in BINS[:3])
    ch = {b: 100 * (G[b]["za"]["abs_median"] / G[b]["dp2"]["abs_median"] - 1) for b in ("pooled", "long >=100mm")}
    out["verdict"] = dict(criterion1=bool(c1), criterion2=bool(all(v <= -10 for v in ch.values())), change_pct=ch)
    print("verdict", out["verdict"])
    per_mm = {}
    for mm in sorted({x["focal_mm"] for x in rows}):
        R = [x for x in rows if x["focal_mm"] == mm]
        per_mm[mm] = {k: float(np.median([x["err_pct"][k] for x in R])) for k in ("dp2", "za")}
        per_mm[mm]["adopted"] = int(sum(x["adopted"] for x in R))
        print(f"  {mm:3d}mm n={len(R):2d} adopted {per_mm[mm]['adopted']:2d}  dp2 {per_mm[mm]['dp2']:+6.1f}%  za {per_mm[mm]['za']:+6.1f}%")
    out["per_mm"], out["rows"] = per_mm, rows
    json.dump(out, open(f"{RES}/e6/e6_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
