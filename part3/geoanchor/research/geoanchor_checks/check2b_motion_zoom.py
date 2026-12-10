"""GeoAnchor check 2b (part3/geoanchor_checks/PREREG_0a.md): can a depth-stratified scale separate optical zoom from
camera motion towards the scene?

Forward motion magnifies a point at depth Z by about Z / (Z - t_z), so log s grows linearly with inverse depth; a zoom
magnifies every depth alike. Fitting log s per inverse-depth layer against the layer's (normalised) inverse depth and
keeping the intercept (inverse depth -> 0, i.e. infinitely far) keeps the zoom and drops the translation.

  infer   (server GPU): Depth Pro 2 per-frame inverse depth on the frames actually fed (control clips: zoomed frames).
  analyze (server CPU): E6 registration (unchanged) -> uncorrected edges; depth-stratified intercept -> corrected
          edges; E6 least squares + residual pruning for both; spans; PREREG_0a decision.

    cd ~/p3_gap && env/bin/python code/part3/geoanchor_checks/check2b_motion_zoom.py infer --out ~/p3_gap/geoanchor/check2b
    cd ~/p3_gap && env/bin/python code/part3/geoanchor_checks/check2b_motion_zoom.py analyze --out ~/p3_gap/geoanchor/check2b
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "structfocal"))
from e6_zoomanchor import MIN_INL, MIN_INL_RATIO, RANSAC_PX, RATIO, SMAX, solve  # noqa: E402

DATA = os.path.expanduser("~/p3_data")
T = 40
KS = (1, 2, 4, 8)
NLAYER, MIN_PTS, MAX_PAIRS, MIN_DIST = 4, 8, 2000, 0.05
LOG115 = float(np.log(1.15))


def clips():
    out = []
    for s in ("long_office_household", "structure_notexture_far", "structure_texture_far"):
        f = sorted(glob.glob(f"{DATA}/tum/rgbd_dataset_freiburg3_{s}/rgb/*.png"))
        out.append(dict(name=f"tum_{s}", dataset="tum", files=f[len(f) // 4:][::6][:T]))
    for s in ("balloon2", "crowd2", "person_tracking2"):
        # full sequences; on the server ~/p3_data/bonn holds a 190-frame trim used by other experiments
        root = f"{DATA}/bonn_full" if os.path.isdir(f"{DATA}/bonn_full") else f"{DATA}/bonn"
        f = sorted(glob.glob(f"{root}/rgbd_bonn_{s}/rgb/*.png"))
        out.append(dict(name=f"bonn_{s}", dataset="bonn", files=f[len(f) // 4:][::6][:T]))
    f = sorted(glob.glob(f"{DATA}/kitti/2011_09_26/2011_09_26_drive_0005_sync/image_02/data/*.png"))
    out.append(dict(name="kitti_0005", dataset="kitti", files=f[::3][:T]))
    for c in out:
        assert len(c["files"]) == T, (c["name"], len(c["files"]))
    return out


def zooms(control):
    return [2.0 ** (t / (T - 1)) if control else 1.0 for t in range(T)]


def zoomed(img, z):
    if z == 1.0:
        return img
    H, W = img.shape[:2]
    w, h = int(round(W / z)), int(round(H / z))
    x0, y0 = (W - w) // 2, (H - h) // 2
    return cv2.resize(img[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_CUBIC)


def infer(a):
    import torch
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms("depthpro2-h")
    model = model.to("cuda").eval()
    os.makedirs(a.out, exist_ok=True)
    for c in clips():
        for control in (False, True):
            dst = f"{a.out}/inv_{c['name']}_{'ctrl' if control else 'norm'}.npz"
            if os.path.exists(dst):
                continue
            t0, invs = time.time(), []
            for p, z in zip(c["files"], zooms(control)):
                img = zoomed(cv2.imread(p, cv2.IMREAD_COLOR)[..., ::-1].copy(), z).copy()
                H, W = img.shape[:2]
                with torch.no_grad():
                    inv = model.predict_inverse_depth(transform(img).to("cuda")[None])[0].float().cpu().numpy().squeeze()
                if inv.shape != (H, W):
                    inv = cv2.resize(inv, (W, H), interpolation=cv2.INTER_LINEAR)
                s = max(1, int(round(W / 480)))
                invs.append(inv[::s, ::s].astype(np.float32))
            np.savez_compressed(dst, inv=np.stack(invs), stride=s, W=W, H=H)
            print(f"{c['name']} {'ctrl' if control else 'norm'}: {time.time() - t0:.0f} s", flush=True)


def register_pts(fa, fb, bf):
    """E6 register() (same thresholds), additionally returning the inlier point pairs."""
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
    s = float(np.hypot(A[0, 0], A[1, 0]))
    if n < MIN_INL or n / len(m) < MIN_INL_RATIO or not (1 / SMAX <= s <= SMAX):
        return None
    k = inl.ravel().astype(bool)
    return dict(logs=float(np.log(s)), inliers=n, pa=pa[k], pb=pb[k])


def stratified(pa, pb, inv, stride, W, rng):
    """Intercept of log s_layer vs normalised inverse depth (None if < 3 usable layers)."""
    h, w = inv.shape
    iy = np.clip(np.round(pa[:, 1] / stride).astype(int), 0, h - 1)
    ix = np.clip(np.round(pa[:, 0] / stride).astype(int), 0, w - 1)
    iota = inv[iy, ix].astype(np.float64)
    ok = np.isfinite(iota) & (iota > 0)
    pa, pb, iota = pa[ok], pb[ok], iota[ok]
    if len(iota) < NLAYER * MIN_PTS:
        return None, []
    iota = iota / np.median(iota)
    edges = np.quantile(iota, np.linspace(0, 1, NLAYER + 1))
    lay = np.clip(np.searchsorted(edges, iota, side="right") - 1, 0, NLAYER - 1)
    xs, ys, ws = [], [], []
    for l in range(NLAYER):
        idx = np.flatnonzero(lay == l)
        if len(idx) < MIN_PTS:
            continue
        i, j = np.triu_indices(len(idx), 1)
        if len(i) > MAX_PAIRS:
            sel = rng.choice(len(i), MAX_PAIRS, replace=False)
            i, j = i[sel], j[sel]
        da = np.linalg.norm(pa[idx[i]] - pa[idx[j]], axis=1)
        db = np.linalg.norm(pb[idx[i]] - pb[idx[j]], axis=1)
        k = (da >= MIN_DIST * W) & (db > 0)
        if k.sum() < 5:
            continue
        xs.append(float(np.median(iota[idx])))
        ys.append(float(np.median(np.log(db[k] / da[k]))))
        ws.append(float(len(idx)))
    if len(xs) < 3:
        return None, list(zip(xs, ys, ws))
    X = np.stack([np.ones(len(xs)), xs], 1)
    sw = np.sqrt(ws)
    coef = np.linalg.lstsq(X * sw[:, None], np.array(ys) * sw, rcond=None)[0]
    return float(coef[0]), list(zip(xs, ys, ws))


def solve_span(edges, zs):
    if not edges:
        return dict(span=0.0, comp=1, true_span=0.0, lam=[], pruned=0)
    sol = solve(list(range(T)), edges)
    bad = [e for e, v in edges.items() if abs(sol[e[1]][0] - sol[e[0]][0] - v) > 0.05]
    edges = {e: v for e, v in edges.items() if e not in bad}
    sol = solve(list(range(T)), edges)
    comps = {}
    for t, (lam, comp) in sol.items():
        comps.setdefault(comp, []).append((t, lam))
    big = sorted(max(comps.values(), key=len))
    lam = [l for _, l in big]
    ts = [t for t, _ in big]
    return dict(span=float(max(lam) - min(lam)) if len(lam) > 1 else 0.0, comp=len(big),
                true_span=float(np.log(max(zs[t] for t in ts)) - np.log(min(zs[t] for t in ts))),
                lam=[(t, float(l)) for t, l in big], pruned=len(bad))


def run(job):
    c, control, out = job
    z = np.load(f"{out}/inv_{c['name']}_{'ctrl' if control else 'norm'}.npz")
    inv, stride, W = z["inv"], int(z["stride"]), int(z["W"])
    zs = zooms(control)
    sift, bf = cv2.SIFT_create(nfeatures=8000), cv2.BFMatcher(cv2.NORM_L2)
    feats = [sift.detectAndCompute(zoomed(cv2.imread(p, cv2.IMREAD_GRAYSCALE), zz), None)
             for p, zz in zip(c["files"], zs)]
    rng = np.random.default_rng(0)
    unc, cor, rows = {}, {}, []
    for k in KS:
        for t in range(T - k):
            r = register_pts(feats[t], feats[t + k], bf)
            if r is None:
                continue
            unc[(t, t + k)] = r["logs"]
            a, layers = stratified(r["pa"], r["pb"], inv[t], stride, W, rng)
            if a is not None:
                cor[(t, t + k)] = a
            rows.append(dict(t=t, k=k, logs=r["logs"], corrected=a, inliers=r["inliers"],
                             true=float(np.log(zs[t + k] / zs[t])), layers=layers))
    return dict(name=c["name"], dataset=c["dataset"], control=control, edges=rows,
                uncorrected=solve_span(unc, zs), corrected=solve_span(cor, zs))


def analyze(a):
    C = clips()
    jobs = [(c, ctl, a.out) for c in C for ctl in (False, True)]
    with Pool(a.workers) as p:
        res = p.map(run, jobs)
    norm = [r for r in res if not r["control"]]
    ctrl = [r for r in res if r["control"]]
    ctrl_ok = [r["corrected"]["comp"] >= 0.8 * T and abs(r["corrected"]["span"] - r["corrected"]["true_span"]) <= 0.10
               for r in ctrl]
    valid = sum(ctrl_ok) >= 6
    crit_a = sum(r["corrected"]["span"] >= LOG115 for r in norm) == 0
    med_c = float(np.median([r["corrected"]["span"] for r in norm]))
    med_u = float(np.median([r["uncorrected"]["span"] for r in norm]))
    crit_b = med_c <= 0.5 * med_u
    verdict = dict(control_ok=int(sum(ctrl_ok)), valid=bool(valid), crit_a=bool(crit_a),
                   normal_span_ge_log115=int(sum(r["corrected"]["span"] >= LOG115 for r in norm)),
                   median_span_corrected=med_c, median_span_uncorrected=med_u, crit_b=bool(crit_b),
                   passed=bool(valid and crit_a and crit_b))
    # edge-level accuracy on the control (true log zoom of each edge is known)
    ce = [e for r in ctrl for e in r["edges"]]
    edge_err = dict(
        uncorrected_med_abs=float(np.median([abs(e["logs"] - e["true"]) for e in ce])) if ce else None,
        corrected_med_abs=float(np.median([abs(e["corrected"] - e["true"]) for e in ce if e["corrected"] is not None]))
        if ce else None)
    ne = [e for r in norm for e in r["edges"]]
    edge_norm = dict(
        uncorrected_med_abs=float(np.median([abs(e["logs"]) for e in ne])) if ne else None,
        corrected_med_abs=float(np.median([abs(e["corrected"]) for e in ne if e["corrected"] is not None]))
        if ne else None,
        corrected_share=float(np.mean([e["corrected"] is not None for e in ne])) if ne else None)
    json.dump(dict(verdict=verdict, control_edge_err=edge_err, normal_edge=edge_norm, clips=res),
              open(f"{a.out}/check2b.json", "w"), indent=1)
    print(f"{'clip':32s} {'kind':4s}  edges  uncorr span (comp)   corr span (comp)   true")
    for r in res:
        u, c = r["uncorrected"], r["corrected"]
        print(f"{r['name']:32s} {'ctrl' if r['control'] else 'norm'}  {len(r['edges']):4d}   "
              f"{u['span']:.3f} {np.exp(u['span']):.2f}x ({u['comp']:2d})   {c['span']:.3f} {np.exp(c['span']):.2f}x "
              f"({c['comp']:2d})   {c['true_span']:.3f}")
    print("control edge |err| median:", edge_err)
    print("normal edge |log s| median:", edge_norm)
    print("verdict:", verdict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("infer", "analyze"))
    ap.add_argument("--out", default=os.path.expanduser("~/p3_gap/geoanchor/check2b"))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    (infer if a.cmd == "infer" else analyze)(a)
