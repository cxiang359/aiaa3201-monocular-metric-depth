"""Mode Z evaluation (plan sections 4, 7, 9, 10, 11; PREREG_stage2.md).

Experiments
  oracle  (dev)  B0 / B1 / B2 / FT2 / E6 and oracles O0-O3: focal, metric depth, temporal.
  tf      (dev)  training-free grid; frozen selection rule -> z_runs/select_tf.json.
  final   (dev | test)  every baseline + selected TF + learned runs with their dev calibration (calibrate_z.py),
                 the pre-registered final method, bootstrap CIs and verdicts ZV4-ZV7, ZV9.

Methods give x_t = log(f_t / W) per frame; depth = exp(x_t) / inverse depth (Depth Pro 2: depth = f / (W inv)).
Depth metrics per frame (unaligned, GT range ARKit 0.1-8 m / Bonn 0.1-10 m, prediction clipped to the range),
averaged per sequence, then over sequences. Temporal: T1 (s_t = median gt / pred; std log s_t, mean |dlog s_t|),
J(k) on exact pure-zoom correspondences (PZ-A / PZ-D), focal increment error J_f.

    env/bin/python code/part3/geoanchor/run_eval_z.py --experiment oracle --split dev
"""
import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geoanchor.graph_z import ANCHOR_SETS, edge_residual_rms, heuristic_weights, solve, zoomanchor_e6  # noqa: E402
from paths import GA, MANIFESTS  # noqa: E402
from train_z import FIELDS, batch, build, load  # noqa: E402

RAW, RUNS = f"{GA}/z_raw", f"{GA}/z_runs"
DRANGE = dict(arkit=(0.1, 8.0), arkit_train=(0.1, 8.0), bonn=(0.1, 10.0),
              ifs_indoor=(0.1, 20.0), ifs_nature=(0.1, 80.0))  # InFlux++ Synth: PREREG_stage3.md section 4
Q = ("abs_rel", "delta1", "rmse")


# ---------------------------------------------------------------- methods (focal trajectories)
def tf_grid():
    for anc, tf, eta, rob in itertools.product(("A1", "A2", "A3", "A4"), (1, 2, 3), (0.3, 1.0, 3.0, 10.0, 30.0),
                                               (None, 0.02, 0.05)):
        yield dict(anchors=anc, tf=tf, eta=eta, robust=rob, tau=1e-3, lam_geo=1.0)


def run_tf(d, cfg):
    b = batch(d, slice(0, len(d["gt"])))
    cand, unary, edge = heuristic_weights(b, cfg)
    x, var, a = solve(b, cand, unary, edge, cfg["eta"], None, cfg.get("robust"))
    return x, edge_residual_rms(b, x, edge)


def baselines(d):
    W = torch.tensor([m["W"] for m in d["meta"]], dtype=torch.float64)[:, None]
    T = d["gt"].shape[1]
    pad = lambda v: torch.tensor(v + [v[-1]] * (T - len(v)), dtype=torch.float64)  # noqa: E731
    f_video = torch.stack([pad(m["f_video"]) for m in d["meta"]])
    out = dict(B0=torch.log(f_video / W), B1=d["anchors"][..., 0].clone(), FT2=d["anchors"][..., 1].clone())
    e6 = []
    for n, m in enumerate(d["meta"]):
        t = m["T"]
        edges = {(int(i), int(j)): float(l) for (i, j), l, ok in
                 zip(d["edge_index"][n].tolist(), d["edge_l"][n].tolist(), d["emask"][n].tolist()) if ok}
        f, _ = zoomanchor_e6(np.array(m["f_frame"]), edges, t)
        e6.append(pad(list(np.log(f / m["W"]))))
    out["E6"] = torch.stack(e6)
    gt = d["gt"]
    med = torch.stack([gt[n, :m["T"]].median().repeat(T) for n, m in enumerate(d["meta"])])
    out.update(O0=med, O1=gt.clone())
    return out


def apply_calib(x, rms, fallback, calib):
    adopt = rms <= calib["tau"]
    return torch.where(adopt[:, None], x, fallback), adopt


# ---------------------------------------------------------------- metrics
def focal_metrics(x, d):
    y, m = d["gt"], d["fmask"]
    e = torch.expm1(x - y)
    per_seq = ((e.abs() * m).sum(1) / m.sum(1)).numpy()
    signed = ((e * m).sum(1) / m.sum(1)).numpy()
    inc = (x[:, 1:] - x[:, :-1]) - (y[:, 1:] - y[:, :-1])
    mi = m[:, 1:] & m[:, :-1]
    jf = ((inc.abs() * mi).sum(1) / mi.sum(1).clamp_min(1)).numpy()
    ef = e.abs()[m].numpy()
    return dict(per_seq=per_seq, signed=signed, jf=jf, frame_abs=ef)


def gt_frames(c, s, shape):
    out = []
    for fr in c["frames"]:
        if not fr.get("depth"):
            return None
        g = cv2.imread(fr["depth"], cv2.IMREAD_UNCHANGED)
        if g is None:
            out.append(np.zeros(shape))
            continue
        g = g.astype(np.float64) / fr.get("depth_scale", 1000.0)
        if "base" in fr and tuple(g.shape[1::-1]) != tuple(fr["base"]):
            g = cv2.resize(g, tuple(fr["base"]), interpolation=cv2.INTER_NEAREST)
        x0, y0, w, h = fr["crop"]
        g = cv2.resize(g[y0:y0 + h, x0:x0 + w], tuple(fr["full"]), interpolation=cv2.INTER_NEAREST)
        out.append(g[::s, ::s][:shape[0], :shape[1]])
    return np.stack(out)


def base_gt(fr):
    g = cv2.imread(fr["depth"], cv2.IMREAD_UNCHANGED).astype(np.float64) / fr.get("depth_scale", 1000.0)
    if "base" in fr and tuple(g.shape[1::-1]) != tuple(fr["base"]):
        g = cv2.resize(g, tuple(fr["base"]), interpolation=cv2.INTER_NEAREST)
    return g


def depth_job(args):
    c, xs, invsel = args  # xs: {method: np [T] log phi}; invsel: {method: "video" | "single"}
    z = np.load(f"{RAW}/{c['name']}.npz")
    s = int(z["stride"])
    inv = {"video": z["inv_video"].astype(np.float64)}
    if "inv_single" in z.files:
        inv["single"] = z["inv_single"].astype(np.float64)
    T, h, w = inv["video"].shape
    G = gt_frames(c, s, (h, w))
    if G is None:
        return None
    G = G[:, :h, :w]
    lo, hi = DRANGE.get(c["dataset"], (0.1, 10.0))
    res = {}
    pure = c["group"] in ("PZ-A", "PZ-D")
    if pure:  # exact correspondences: one source image; points inside the smallest crop, base coordinates
        fr0 = c["frames"][0]
        bg = base_gt(fr0)
        boxes = [f["crop"] for f in c["frames"]]
        bx0, by0 = max(b[0] for b in boxes), max(b[1] for b in boxes)
        bx1, by1 = min(b[0] + b[2] for b in boxes), min(b[1] + b[3] for b in boxes)
        uu, vv = np.meshgrid(np.linspace(bx0 + 2, bx1 - 3, 48), np.linspace(by0 + 2, by1 - 3, 36))
        uu, vv = uu.ravel(), vv.ravel()
        gp = bg[np.clip(np.round(vv).astype(int), 0, bg.shape[0] - 1), np.clip(np.round(uu).astype(int), 0, bg.shape[1] - 1)]
        okp = (gp > lo) & (gp < hi)
    for k, x in xs.items():
        iv = inv[invsel.get(k, "video")] if invsel.get(k, "video") in inv else None
        if iv is None:
            continue
        iv = np.maximum(iv, 1e-8)
        per, logs = [], []
        for t in range(T):
            g = G[t]
            pred = math.exp(x[t]) / iv[t]
            m = (g > lo) & (g < hi) & np.isfinite(pred)
            if m.sum() < 50:
                continue
            p, gg = np.clip(pred[m], lo, hi), g[m]
            r = np.maximum(p / gg, gg / p)
            per.append([np.mean(np.abs(p - gg) / gg), np.mean(r < 1.25), np.sqrt(np.mean((p - gg) ** 2))])
            logs.append(math.log(np.median(gg / pred[m])))
        if not per:
            continue
        per = np.array(per)
        dl = np.abs(np.diff(logs)) if len(logs) > 1 else np.zeros(1)
        out = dict(abs_rel=float(per[:, 0].mean()), delta1=float(per[:, 1].mean()), rmse=float(per[:, 2].mean()),
                   t1_std=float(np.std(logs)), t1_jump=float(dl.mean()), t1_max=float(dl.max()),
                   scale_bias=float(abs(np.median(logs))))
        if pure:
            E = []
            for t, f in enumerate(c["frames"]):
                x0, y0, cw, chh = f["crop"]
                sx, sy = f["full"][0] / cw, f["full"][1] / chh
                ut = ((uu - x0 + 0.5) * sx - 0.5) / s
                vt = ((vv - y0 + 0.5) * sy - 0.5) / s
                iu = np.clip(np.round(ut).astype(int), 0, w - 1)
                ivv = np.clip(np.round(vt).astype(int), 0, h - 1)
                E.append(np.log(math.exp(x[t]) / iv[t][ivv, iu]) - np.log(np.maximum(gp, 1e-6)))
            E = np.array(E)
            for kk in (1, 4, 8):
                if T > kk:
                    out[f"J{kk}"] = float(np.mean(np.abs(E[kk:, okp] - E[:-kk, okp])))
        res[k] = out
    # O3: per-frame AbsRel-optimal scale with GT (diagnostic; weighted median, no clipping in the fit)
    iv = np.maximum(inv["video"], 1e-8)
    per = []
    for t in range(T):
        g = G[t]
        m = (g > lo) & (g < hi)
        if m.sum() < 50:
            continue
        v, wgt = iv[t][m] * g[m], 1.0 / (iv[t][m] * g[m])
        o = np.argsort(v)
        cw = np.cumsum(wgt[o])
        phi = v[o][np.searchsorted(cw, cw[-1] / 2)]
        p, gg = np.clip(phi / iv[t][m], lo, hi), g[m]
        r = np.maximum(p / gg, gg / p)
        per.append([np.mean(np.abs(p - gg) / gg), np.mean(r < 1.25), np.sqrt(np.mean((p - gg) ** 2))])
    if per:
        per = np.array(per)
        res["O3"] = dict(abs_rel=float(per[:, 0].mean()), delta1=float(per[:, 1].mean()), rmse=float(per[:, 2].mean()))
    return res


def bootstrap(vals_m, vals_b, clusters, n=10000, seed=0):
    """Relative change of the cluster-resampled mean (m / b - 1), 95 % percentile CI."""
    rng = np.random.default_rng(seed)
    cl = sorted(set(clusters))
    idx = {c: [i for i, x in enumerate(clusters) if x == c] for c in cl}
    vm, vb = np.asarray(vals_m), np.asarray(vals_b)
    point = vm.mean() / vb.mean() - 1
    bs = []
    for _ in range(n):
        pick = np.concatenate([idx[c] for c in rng.choice(cl, len(cl))])
        bs.append(vm[pick].mean() / vb[pick].mean() - 1)
    return float(point), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarize(d, X, depth_rows, methods):
    meta = d["meta"]
    groups = sorted({(m["group"], m["dataset"]) for m in meta})
    out = {}
    for g in groups + [("all", "all")]:
        sel = [i for i, m in enumerate(meta) if g == ("all", "all") or (m["group"], m["dataset"]) == g]
        G = dict(n=len(sel))
        for k in methods:
            if k not in X:
                continue
            fm = focal_metrics(X[k][sel], {kk: d[kk][sel] for kk in ("gt", "fmask")})
            G[k] = dict(focal_abs_mean=float(fm["per_seq"].mean()), focal_abs_median_frame=float(np.median(fm["frame_abs"])),
                        focal_signed_mean=float(fm["signed"].mean()), jf=float(fm["jf"].mean()),
                        d10=float(np.mean(fm["frame_abs"] < 0.10)), d25=float(np.mean(fm["frame_abs"] < 0.25)))
            rows = [depth_rows[i][k] for i in sel if depth_rows[i] and k in depth_rows[i]]
            if rows:  # J(k) exists only for pure-zoom sequences: average each metric over the rows that have it
                for q in sorted({q for r in rows for q in r}):
                    v = [r[q] for r in rows if q in r]
                    G[k][q] = float(np.mean(v))
                    G[k][f"n_{q}"] = len(v)
                G[k]["n_depth"] = len(rows)
        out[f"{g[0]} {g[1]}"] = G
    return out


def depth_all(d, X, invsel, split, workers):
    clips = {c["name"]: c for c in json.load(open(f"{MANIFESTS}/z_{split}.json"))}
    jobs = [(clips[m["name"]], {k: X[k][i, :m["T"]].numpy() for k in X}, invsel) for i, m in enumerate(d["meta"])]
    with Pool(workers) as p:
        return p.map(depth_job, jobs, chunksize=2)


def print_table(S, methods, keys=("focal_abs_mean", "jf", "abs_rel", "delta1", "rmse", "t1_jump", "J1")):
    for g, G in S.items():
        print(f"== {g} (n={G['n']})")
        for k in methods:
            if k in G:
                print(f"  {k:10s} " + "  ".join(f"{q} {G[k][q]:.4f}" for q in keys if q in G[k]))


# ---------------------------------------------------------------- experiments
def exp_oracle(a):
    d = load("dev")
    X = baselines(d)
    X["B2"], X["O2"] = X["B1"].clone(), X["O1"].clone()
    invsel = dict(B2="single", O2="single")
    rows = depth_all(d, X, invsel, "dev", a.workers)
    methods = ["B0", "B1", "B2", "FT2", "E6", "O0", "O1", "O2", "O3"]
    S = summarize(d, X, rows, methods)
    for g in S:  # O3 is depth-only
        rr = [rows[i]["O3"] for i, m in enumerate(d["meta"])
              if rows[i] and "O3" in rows[i] and (g.startswith("all") or f"{m['group']} {m['dataset']}" == g)]
        if rr:
            S[g]["O3"] = {q: float(np.mean([r[q] for r in rr])) for q in Q}
    print_table(S, methods)
    json.dump(S, open(f"{RUNS}/oracle_dev.json", "w"), indent=1)


def exp_tf(a):
    d = load("dev")
    X0 = baselines(d)
    meta = d["meta"]
    b1 = focal_metrics(X0["B1"], d)["per_seq"]
    is_d = np.array([m["group"] == "PZ-D" for m in meta])
    res = []
    for cfg in tf_grid():
        x, _ = run_tf(d, cfg)
        fm = focal_metrics(x, d)["per_seq"]
        res.append(dict(config=cfg, dev_focal=float(fm[~is_d].mean()), identity_focal=float(fm[is_d].mean()),
                        identity_b1=float(b1[is_d].mean())))
    # frozen rule (PREREG_stage2 3.3): identity controls not worse than B1 by > 0.5 pp; minimise dev focal error on
    # PZ-A + PZ-B; ties -> simpler (lower tf level, no robust, smaller eta)
    ok = [r for r in res if r["identity_focal"] <= r["identity_b1"] + 0.005]
    best = min(ok, key=lambda r: (round(r["dev_focal"], 5), r["config"]["tf"], r["config"]["robust"] is not None,
                                  r["config"]["eta"]))
    e6 = focal_metrics(X0["E6"], d)["per_seq"]
    print(f"TF grid: {len(res)} configs, {len(ok)} pass the identity rule. B1 {b1[~is_d].mean():.4f}  "
          f"E6 {e6[~is_d].mean():.4f}  best {best['dev_focal']:.4f} {best['config']}")
    for v in (1, 2, 3):
        rv = [r for r in ok if r["config"]["tf"] == v]
        if rv:
            bv = min(rv, key=lambda r: r["dev_focal"])
            print(f"  best TF-{v}: {bv['dev_focal']:.4f} {bv['config']}")
    rb = [r for r in ok if r["config"]["robust"] is not None]
    if rb:
        bv = min(rb, key=lambda r: r["dev_focal"])
        print(f"  best TF-4 (robust): {bv['dev_focal']:.4f} {bv['config']}")
    json.dump(dict(config=best["config"], dev_focal=best["dev_focal"], grid=res), open(f"{RUNS}/select_tf.json", "w"),
              indent=1, default=str)


def learned_x(run, d):
    ck = torch.load(f"{RUNS}/{run}/best.pt", weights_only=False)
    m = build(ck["cfg"], d["xf"].shape[-1], d["xe"].shape[-1]).double()
    m.load_state_dict(ck["state"])
    m.eval()
    with torch.no_grad():
        b = batch(d, slice(0, len(d["gt"])))
        x, aux = m(b)
        rms = edge_residual_rms(b, x, aux["edge_w"], aux["bias"])
    return x, rms


def exp_final(a):
    d = load(a.split)
    X = baselines(d)
    X["B2"] = X["B1"].clone()
    invsel = dict(B2="single", O2="single")
    X["O2"] = X["O1"].clone()
    tf = json.load(open(f"{RUNS}/select_tf.json"))["config"]
    x, rms = run_tf(d, tf)
    cal = json.load(open(f"{RUNS}/calib_TF.json"))
    X["TF"], ad = apply_calib(x, rms, X["B1"], cal)
    adopted = {"TF": ad.numpy().tolist()}
    for r in a.runs:
        x, rms = learned_x(r, d)
        cal = json.load(open(f"{RUNS}/calib_{r}.json"))
        X[r], ad = apply_calib(x, rms, X["B1"], cal)
        adopted[r] = ad.numpy().tolist()
    vf = f"{GA}/z_vfocal_{a.split}.json"
    if os.path.exists(vf):  # B3: GeoAnchor V v2 (shared calibrated focal), precompute/z_to_v.py
        V = json.load(open(vf))
        T = d["gt"].shape[1]
        X["B3"] = torch.stack([torch.full((T,), math.log(V[m["name"]] / m["W"]), dtype=torch.float64) for m in d["meta"]])
    final = json.load(open(f"{RUNS}/final_choice.json"))["method"] if os.path.exists(f"{RUNS}/final_choice.json") else "TF"
    rows = depth_all(d, X, invsel, a.split, a.workers)
    methods = [k for k in ("B0", "B1", "B2", "B3", "FT2", "E6", "TF", *a.runs, "O0", "O1", "O2") if k in X]
    S = summarize(d, X, rows, methods)
    print_table(S, methods)
    meta = d["meta"]
    # bootstrap (clustered by source scene) on PZ-A, relative AbsRel / focal error vs B0 and B1
    boot = {}
    for grp in ("PZ-A", "PZ-B"):
        sel = [i for i, m in enumerate(meta) if m["group"] == grp and rows[i]]
        if not sel:
            continue
        cl = [meta[i]["source"] for i in sel]
        for k in methods:
            if k.startswith("O") or k not in rows[sel[0]]:
                continue
            for base in ("B0", "B1"):
                boot[f"{grp} {k} vs {base} abs_rel"] = bootstrap([rows[i][k]["abs_rel"] for i in sel],
                                                                 [rows[i][base]["abs_rel"] for i in sel], cl)
            fk, fb = focal_metrics(X[k], d)["per_seq"], focal_metrics(X["B1"], d)["per_seq"]
            boot[f"{grp} {k} vs B1 focal"] = bootstrap(fk[sel], fb[sel], cl)
    nw = lambda g, b: (round(g["abs_rel"], 3) <= round(b["abs_rel"], 3) and round(g["delta1"], 3) >= round(b["delta1"], 3)  # noqa: E731
                       and round(g["rmse"], 3) <= round(b["rmse"], 3))
    A = S.get("PZ-A arkit", {})
    ver = {}
    if final in A and "abs_rel" in A.get(final, {}):
        F, B0, B1 = A[final], A["B0"], A["B1"]
        ver["final_method"] = final
        ver["ZV4_abs_rel_vs_B0_pct"] = 100 * (F["abs_rel"] / B0["abs_rel"] - 1)
        ver["ZV4_pass"] = ver["ZV4_abs_rel_vs_B0_pct"] <= -10 and round(F["delta1"], 3) >= round(B0["delta1"], 3) \
            and round(F["rmse"], 3) <= round(B0["rmse"], 3)
        ver["ZV5_pass"] = round(F["t1_jump"], 3) <= round(B0["t1_jump"], 3) and round(F.get("J1", 0), 3) <= round(B0.get("J1", 0), 3)
        ver["ZV6_pass"] = round(F["jf"], 4) <= round(B1["jf"], 4)
        tfm = A["TF"]
        if final != "TF":
            ver["ZV7_focal_vs_TF_pct"] = 100 * (F["focal_abs_mean"] / tfm["focal_abs_mean"] - 1)
            ver["ZV7_pass"] = ver["ZV7_focal_vs_TF_pct"] <= -5 and nw(F, tfm)
        else:
            ver["ZV7_pass"] = None
        ver["PZ-D_not_worse_than_B1"] = S.get("PZ-D arkit", {}).get(final, {}).get("focal_abs_mean", 0) <= \
            S.get("PZ-D arkit", {}).get("B1", {}).get("focal_abs_mean", 0) + 0.005
        ver["ZV9_PZ-B"] = {k: S.get("PZ-B bonn", {}).get(k) for k in (final, "B0", "B1")}
    print(json.dumps(ver, indent=1, default=str))
    for k, v in boot.items():
        print(f"  {k}: {100 * v[0]:+.1f}% [{100 * v[1][0]:+.1f}, {100 * v[1][1]:+.1f}]")
    json.dump(dict(split=a.split, final=final, summary=S, bootstrap=boot, verdicts=ver, adopted=adopted,
                   tf=tf, runs=a.runs), open(f"{RUNS}/final_{a.split}.json", "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, choices=["oracle", "tf", "final"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    dict(oracle=exp_oracle, tf=exp_tf, final=exp_final)[a.experiment](a)


if __name__ == "__main__":
    main()
