"""GeoAnchor-U evaluation (UNIFIED_PLAN.md). Re-uses every existing cache; no new GPU inference.

Parts
  v       --split dev | test | nyu   V / S routing on the stage-1 store (E2 dev / E2 test / NYU 654 x 3):
                                     dp2, r0 (= E2), ft2 (raw), gt, U_<rule> for the 5 candidate rules.
                                     NYU is single-image -> S: U must equal Depth Pro 2 bit for bit (asserted).
  z       --split dev | test | srraw Z routing on the Mode Z store (PZ dev / PZ test / SR-RAW 341):
                                     B0, B1, FT2, E6, TF (Mode Z, calibrated), O1, U_<rule>_<frame_rule> (5 x 3).
  select                             the dev selection rule of UNIFIED_PLAN.md 2.5 on all of the above
                                     (every one of these sets is already used -> all of them are dev for stage 3).

    env/bin/python code/part3/geoanchor/run_eval_u.py --part v --split dev
    env/bin/python code/part3/geoanchor/run_eval_u.py --part z --split srraw
    env/bin/python code/part3/geoanchor/run_eval_u.py --part select
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geoanchor import unified as U  # noqa: E402
from paths import GA, MANIFESTS, RUNS, STORE  # noqa: E402

OUT = f"{GA}/u_runs"
Q = ("abs_rel", "delta1", "rmse")
ZCFG = [f"U_{r}_{f}" for r in U.RULES for f in U.FRAME_RULES]
SR_BINS = (("short", 0, 50), ("mid", 50, 100), ("long", 100, 1e9), ("pooled", 0, 1e9))


def r3(x):
    return round(float(x), 3)


def not_worse(g, b):
    return r3(g["abs_rel"]) <= r3(b["abs_rel"]) and r3(g["delta1"]) >= r3(b["delta1"]) and r3(g["rmse"]) <= r3(b["rmse"])


# ------------------------------------------------------------------------------------------------ V / S
def part_v(a):
    import torch
    from run_eval import nyu_job, video_job
    d = torch.load(f"{STORE}/{a.split}.pt", weights_only=False)
    ft2 = json.load(open(f"{RUNS}/ft_head_v2/focals_{a.split}.json"))
    clips = {} if a.split == "nyu" else {c["name"]: c for c in json.load(open(f"{MANIFESTS}/{a.split}.json"))}
    rows, jobs = [], []
    for i, m in enumerate(d["meta"]):
        if m["kind"] != "full":
            continue
        f0, fs = float(m["f0"]), float(m["r0_focal"])
        f_gt = f0 * math.exp(float(d["y"][i]))
        foc = dict(dp2=f0, r0=U.pick(f0, dict(struct=fs), "struct")[0], ft2=float(ft2[m["name"]]), gt=f_gt)
        src = {}
        for r in U.RULES:
            if a.split == "nyu" or m["T"] == 1:  # S: single images are never corrected
                foc[f"U_{r}"], src[r] = U.single(f0), "single"
                assert foc[f"U_{r}"] == f0
            else:
                foc[f"U_{r}"], src[r] = U.video(f0, fs, float(ft2[m["name"]]), r)
        rows.append(dict(clip=m["name"], dataset=m["dataset"], crop=float(m["crop_factor"]), T=int(m["T"]), focal=foc,
                         src=src, focal_err_pct={k: 100 * (v / f_gt - 1) for k, v in foc.items()}))
        jobs.append((dict(m), foc, clips.get(m["name"])))
    with Pool(a.workers) as p:
        mets = p.map(nyu_job if a.split == "nyu" else video_job, jobs, chunksize=2)
    keep = []
    for r, mt in zip(rows, mets):
        if "missing_gt" in mt:
            continue
        r["metrics"] = mt
        keep.append(r)
    print(f"V {a.split}: {len(keep)} clips with GT ({len(rows) - len(keep)} skipped without GT)")
    methods = list(keep[0]["focal"])
    res = dict(split=a.split, rows=keep, groups=group_v(keep, methods))
    print_v(res["groups"], methods)
    if a.split == "nyu":
        same = all(r["focal"][f"U_{x}"] == r["focal"]["dp2"] for r in keep for x in U.RULES)
        print(f"S check (NYU): U focal bit-identical to Depth Pro 2 on all {len(keep)} images: {same}")
        res["S_bitwise_identical"] = same
    json.dump(res, open(f"{OUT}/v_{a.split}.json", "w"), indent=1, default=float)


def group_v(rows, methods):
    G = {}
    for key in sorted({(r["dataset"], r["crop"]) for r in rows}) + [("pooled", None)]:
        R = rows if key[0] == "pooled" else [r for r in rows if (r["dataset"], r["crop"]) == key]
        name = "pooled" if key[0] == "pooled" else f"{key[0]} {key[1]}x"
        G[name] = dict(n=len(R), **{k: {q: float(np.mean([r["metrics"][k][q] for r in R])) for q in Q} for k in methods},
                       adopted={x: int(sum(r["src"][x] not in ("dp2", "single") for r in R)) for x in U.RULES},
                       focal_abs_err_median_pct={k: float(np.median([abs(r["focal_err_pct"][k]) for r in R]))
                                                 for k in methods})
    return G


def print_v(G, methods):
    print("group".ljust(16) + " n  " + "".join(f"{k:>21s}" for k in methods))
    for g, v in G.items():
        print(f"{g:16s}{v['n']:3d}  " + "".join(f"  {v[k]['abs_rel']:.3f} {v[k]['delta1']:.3f} {v[k]['rmse']:.3f}"
                                                 for k in methods))


# ------------------------------------------------------------------------------------------------ Z
# stage 3 (STAGE3_PLAN M1-M3): U_<rule>_<frame> = widest-frame anchor; Uw_<rule>_<frame> = v1 wide-set anchor (ablation)
ZCFG = [f"U_{r}_{f}" for r in U.RULES for f in U.FRAME_RULES]
ZCFG_W = [f"Uw_{r}_{f}" for r in U.RULES for f in U.FRAME_RULES]


def z_focals(d):
    """Unified-method focals per sequence, as log(f / W) padded to the store's T."""
    import torch
    T = d["gt"].shape[1]
    keys = ZCFG + ZCFG_W
    X = {k: torch.zeros_like(d["gt"]) for k in keys}
    srcs = {k: [] for k in keys}
    for n, m in enumerate(d["meta"]):
        t, W = m["T"], m["W"]
        f_dp2 = np.array(m["f_frame"], dtype=np.float64)
        f_ft2 = np.array(m["f_ft2"], dtype=np.float64)
        am = d["amask"][n, :t, 2].numpy()
        f_st = np.where(am, np.exp(d["anchors"][n, :t, 2].numpy()) * W, np.nan)
        edges = {(int(i), int(j)): float(l) for (i, j), l, ok in
                 zip(d["edge_index"][n].tolist(), d["edge_l"][n].tolist(), d["emask"][n].tolist()) if ok}
        for pre, anc in (("U", "widest"), ("Uw", "wideset")):
            for r in U.RULES:
                for fr in U.FRAME_RULES:
                    f, info = U.zoom_sequence(f_dp2, f_st, f_ft2, edges, r, fr, anchor=anc)
                    x = np.log(f / W)
                    k = f"{pre}_{r}_{fr}"
                    X[k][n] = torch.tensor(list(x) + [x[-1]] * (T - t), dtype=torch.float64)
                    srcs[k].append(dict(src=info["src"], adopted=int(info["adopted"].sum())))
    return X, srcs


def influx_table(d, X, methods, split):
    """Per-frame focal error on InFlux-Real (no depth): groups by video kind and GT horizontal FoV."""
    man = {c["name"]: c for c in json.load(open(f"{MANIFESTS}/z_{split}.json"))}
    rows = []
    for n, m in enumerate(d["meta"]):
        c = man[m["name"]]
        for t in range(m["T"]):
            f = c["frames"][t]
            rows.append(dict(video=c["source"], kind=c["traj"], extrap=bool(f.get("extrapolated", False)),
                             hfov=float(2 * np.degrees(np.arctan(m["W"] / 2 / f["K"][0]))),
                             **{k: float(np.expm1(X[k][n, t] - d["gt"][n, t])) for k in methods}))
    groups = {"zoom": lambda r: r["kind"] == "zoom", "nozoom": lambda r: r["kind"] == "nozoom",
              "hfov>=40": lambda r: r["hfov"] >= 40, "hfov20-40": lambda r: 20 <= r["hfov"] < 40,
              "hfov<20": lambda r: r["hfov"] < 20, "zoom hfov<20": lambda r: r["kind"] == "zoom" and r["hfov"] < 20,
              "zoom hfov>=40": lambda r: r["kind"] == "zoom" and r["hfov"] >= 40, "all": lambda r: True}
    out = {}
    for g, sel in groups.items():
        R = [r for r in rows if sel(r) and not r["extrap"]]
        if R:
            out[g] = dict(n=len(R), n_videos=len({r["video"] for r in R}),
                          **{k: dict(abs_median=100 * float(np.median([abs(r[k]) for r in R])),
                                     signed_median=100 * float(np.median([r[k] for r in R])),
                                     r10=float(np.mean([abs(r[k]) < 0.10 for r in R])),
                                     over25=float(np.mean([abs(r[k]) > 0.25 for r in R]))) for k in methods})
    return out, rows


def part_z(a):
    from run_eval_z import RUNS as ZRUNS, apply_calib, baselines, depth_all, run_tf, summarize
    from train_z import load
    d = load(a.split)
    X = baselines(d)
    X = {k: X[k] for k in ("B0", "B1", "FT2", "E6", "O1")}
    X["B2"] = X["B1"].clone()  # official per-frame single-image mode: same focal as B1, single-image inverse depth
    tf = json.load(open(f"{ZRUNS}/select_tf.json"))["config"]
    x, rms = run_tf(d, tf)
    X["TF"], _ = apply_calib(x, rms, X["B1"], json.load(open(f"{ZRUNS}/calib_TF.json")))
    XU, srcs = z_focals(d)
    X.update(XU)
    methods = ["B0", "B1", "B2", "FT2", "E6", "TF", *ZCFG, *ZCFG_W, "O1"]
    res = dict(split=a.split, src=srcs)
    focal_only = a.split in ("srraw", "influxpilot", "influxval")
    if a.split == "srraw":
        res["groups"] = srraw_bins(d, X, [k for k in methods if k not in ("O1", "B2")])
        for g, G in res["groups"].items():
            print(f"{g:7s} n={G['n']:4d} " + "  ".join(f"{k} {G[k]['abs_median']:.1f}" for k in methods if k in G))
    elif focal_only:
        res["groups"], res["rows"] = influx_table(d, X, [k for k in methods if k not in ("O1", "B2")], a.split)
        for g, G in res["groups"].items():
            print(f"{g:14s} n={G['n']:4d} v={G['n_videos']:2d} " + "  ".join(
                f"{k} {G[k]['abs_median']:.1f}({G[k]['signed_median']:+.1f})" for k in methods if k in G))
    else:
        rows = depth_all(d, X, dict(B2="single"), a.split, a.workers)
        S = summarize(d, X, rows, methods)
        res["summary"] = S
        res["seq"] = [dict(name=m["name"], group=m["group"], dataset=m["dataset"], source=m["source"], depth=rows[i],
                           focal_abs={k: float(np.mean(np.abs(np.expm1((X[k][i] - d["gt"][i])[:m["T"]].numpy()))))
                                      for k in methods})
                      for i, m in enumerate(d["meta"])]
        for g, G in S.items():
            print(f"== {g} (n={G['n']})")
            for k in methods:
                if k in G:
                    print(f"  {k:22s} " + "  ".join(f"{q} {G[k][q]:.4f}" for q in
                                                    ("focal_abs_mean", "jf", "abs_rel", "delta1", "rmse", "t1_jump", "J1")
                                                    if q in G[k]))
    json.dump(res, open(f"{OUT}/z_{a.split}.json", "w"), indent=1, default=float)


def srraw_bins(d, X, methods):
    man = {c["name"]: c for c in json.load(open(f"{MANIFESTS}/z_srraw.json"))}
    mm, err = [], {k: [] for k in methods}
    for n, m in enumerate(d["meta"]):
        fr = man[m["name"]]["frames"]
        for t in range(m["T"]):
            mm.append(fr[t]["focal_mm"])
            for k in methods:
                err[k].append(float(np.expm1(X[k][n, t] - d["gt"][n, t])))
    mm = np.array(mm)
    out = {}
    for name, lo, hi in SR_BINS:
        s = (mm >= lo) & (mm < hi)
        out[name] = dict(n=int(s.sum()), **{k: dict(abs_median=100 * float(np.median(np.abs(np.array(err[k])[s]))),
                                                    signed_median=100 * float(np.median(np.array(err[k])[s])),
                                                    over25=float(np.mean(np.abs(np.array(err[k])[s]) > 0.25)))
                                            for k in methods})
    return out


# ------------------------------------------------------------------------------------------------ selection
def part_select(a):
    V = [json.load(open(f"{OUT}/v_{s}.json")) for s in ("dev", "test")]
    rows = [r for v in V for r in v["rows"]]
    methods = ["dp2", *[f"U_{r}" for r in U.RULES]]
    G = group_v(rows, methods)
    unit = [g for g in G if g.endswith(" 1.0x")]
    vres = {}
    for r in U.RULES:
        k = f"U_{r}"
        vres[r] = dict(unit_ok={g: not_worse(G[g][k], G[g]["dp2"]) for g in unit}, pooled=G["pooled"][k])
        vres[r]["ok"] = all(vres[r]["unit_ok"].values())
    ok = [r for r in U.RULES if vres[r]["ok"]]
    if ok:
        best = min(G["pooled"][f"U_{r}"]["abs_rel"] for r in ok)
        rule = next(r for r in U.RULES if r in ok and G["pooled"][f"U_{r}"]["abs_rel"] <= best + 0.001)
    else:
        rule = None
    print(f"V-dev (E2 dev + E2 test, {len(rows)} clips): pooled AbsRel DP2 {G['pooled']['dp2']['abs_rel']:.4f}")
    for r in U.RULES:
        print(f"  {r:13s} pooled {vres[r]['pooled']['abs_rel']:.4f} {vres[r]['pooled']['delta1']:.3f} "
              f"{vres[r]['pooled']['rmse']:.3f}  1.0x ok {vres[r]['ok']}  {vres[r]['unit_ok']}")
    print(f"  -> V rule: {rule}")
    Z = {s: json.load(open(f"{OUT}/z_{s}.json")) for s in ("dev", "test", "srraw")}
    zres = {}
    if rule:
        sr = Z["srraw"]["groups"]
        for fr in U.FRAME_RULES:
            k = f"U_{rule}_{fr}"
            pz = {}
            for s in ("dev", "test"):
                S = Z[s]["summary"]
                for g in ("PZ-A arkit", "PZ-B bonn", "PZ-D arkit"):
                    if g in S:
                        pz.setdefault(g, []).append((S[g]["n"], S[g][k]["focal_abs_mean"], S[g]["B1"]["focal_abs_mean"]))
            avg = {g: (sum(n * u for n, u, _ in v) / sum(n for n, _, _ in v), sum(n * b for n, _, b in v) / sum(n for n, _, _ in v))
                   for g, v in pz.items()}
            cons = dict(srraw_short=sr["short"][k]["abs_median"] <= sr["short"]["B1"]["abs_median"] + 0.1,
                        srraw_mid=sr["mid"][k]["abs_median"] <= sr["mid"]["B1"]["abs_median"] + 0.1,
                        pzd=avg["PZ-D arkit"][0] <= avg["PZ-D arkit"][1] + 0.005)
            obj = np.mean([avg["PZ-A arkit"][0] / avg["PZ-A arkit"][1], avg["PZ-B bonn"][0] / avg["PZ-B bonn"][1],
                           sr["pooled"][k]["abs_median"] / sr["pooled"]["B1"]["abs_median"]])
            zres[fr] = dict(constraints=cons, ok=all(cons.values()), objective=float(obj), pz=avg,
                            srraw={b: sr[b][k]["abs_median"] for b in ("short", "mid", "long", "pooled")})
            print(f"  Z {fr:5s} obj {obj:.3f} ok {all(cons.values())} {cons}  PZ-A {avg['PZ-A arkit'][0]:.4f} "
                  f"PZ-B {avg['PZ-B bonn'][0]:.4f} PZ-D {avg['PZ-D arkit'][0]:.4f}  SR-RAW " +
                  " ".join(f"{b} {sr[b][k]['abs_median']:.1f}" for b in ("short", "mid", "long", "pooled")))
        zok = [f for f in U.FRAME_RULES if zres[f]["ok"]]
        if zok:
            bo = min(zres[f]["objective"] for f in zok)
            frame = next(f for f in U.FRAME_RULES if f in zok and zres[f]["objective"] <= bo * 1.01)
        else:
            frame = None
    else:
        frame = None
    print(f"  -> Z frame rule: {frame}")
    json.dump(dict(rule=rule, frame_rule=frame, v=vres, z=zres), open(f"{OUT}/u_choice.json", "w"), indent=1,
              default=float)


def part_select3(a):
    """Stage-3 joint selection (STAGE3_PLAN section 1): one candidate rule for V and Z, frame rule in {all, ratio},
    widest-frame anchor. Constraints: V-dev 1.0x groups not worse than video mode; SR-RAW short / mid median not worse
    than single-image mode + 0.1 pp; PZ-D focal not worse than single-image mode + 0.5 pp; PZ-A T1 <= video mode.
    Objective: mean of 4 ratios to the stronger baseline. Ties within 1 %: rule order, then all before ratio."""
    V = [json.load(open(f"{OUT}/v_{s}.json")) for s in ("dev", "test")]
    rows = [r for v in V for r in v["rows"]]
    G = group_v(rows, ["dp2", *[f"U_{r}" for r in U.RULES]])
    unit = [g for g in G if g.endswith(" 1.0x")]
    Z = {s: json.load(open(f"{OUT}/z_{s}.json")) for s in ("dev", "test", "srraw")}
    sr = Z["srraw"]["groups"]

    def pz(g, k, q):
        v = [(Z[s]["summary"][g]["n"], Z[s]["summary"][g][k][q]) for s in ("dev", "test")
             if g in Z[s]["summary"] and q in Z[s]["summary"][g].get(k, {})]
        return sum(n * x for n, x in v) / sum(n for n, _ in v)
    res = []
    for r in U.RULES:
        vok = all(not_worse(G[g][f"U_{r}"], G[g]["dp2"]) for g in unit)
        for fr in U.FRAME_RULES:
            k = f"U_{r}_{fr}"
            cons = dict(v_unit=vok,
                        srraw_short=sr["short"][k]["abs_median"] <= sr["short"]["B1"]["abs_median"] + 0.1,
                        srraw_mid=sr["mid"][k]["abs_median"] <= sr["mid"]["B1"]["abs_median"] + 0.1,
                        pzd=pz("PZ-D arkit", k, "focal_abs_mean") <= pz("PZ-D arkit", "B1", "focal_abs_mean") + 0.005,
                        pza_t1=r3(pz("PZ-A arkit", k, "t1_jump")) <= r3(pz("PZ-A arkit", "B0", "t1_jump")))
            ratios = dict(
                v=G["pooled"][f"U_{r}"]["abs_rel"] / G["pooled"]["dp2"]["abs_rel"],
                pza=pz("PZ-A arkit", k, "abs_rel") / min(pz("PZ-A arkit", "B0", "abs_rel"), pz("PZ-A arkit", "B2", "abs_rel")),
                pzb=pz("PZ-B bonn", k, "abs_rel") / min(pz("PZ-B bonn", "B0", "abs_rel"), pz("PZ-B bonn", "B2", "abs_rel")),
                srraw=sr["pooled"][k]["abs_median"] / sr["pooled"]["B1"]["abs_median"])
            res.append(dict(rule=r, frame=fr, ok=all(cons.values()), cons=cons, ratios=ratios,
                            obj=float(np.mean(list(ratios.values())))))
            print(f"  {k:22s} obj {res[-1]['obj']:.3f} ok {res[-1]['ok']} " +
                  " ".join(f"{q} {v:.3f}" for q, v in ratios.items()) + "  " +
                  " ".join(q for q, v in cons.items() if not v))
    ok = [x for x in res if x["ok"]]
    choice = None
    if ok:
        best = min(x["obj"] for x in ok)
        order = {r: i for i, r in enumerate(U.RULES)}
        choice = min((x for x in ok if x["obj"] <= best * 1.01),
                     key=lambda x: (order[x["rule"]], U.FRAME_RULES.index(x["frame"])))
    print("  -> stage-3 choice:", None if choice is None else (choice["rule"], choice["frame"]))
    json.dump(dict(choice=None if choice is None else dict(rule=choice["rule"], frame_rule=choice["frame"]), grid=res),
              open(f"{OUT}/u3_choice.json", "w"), indent=1, default=float)


def _boot(stat, clusters, n=10000, seed=0):
    """stat(idx) -> value on the rows idx; clusters: list of cluster ids per row. 95 % percentile CI."""
    rng = np.random.default_rng(seed)
    cl = sorted(set(clusters))
    pos = {c: [i for i, x in enumerate(clusters) if x == c] for c in cl}
    bs = [stat(np.concatenate([pos[c] for c in rng.choice(cl, len(cl))])) for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def part_final3(a):
    """Stage-3 test verdicts (PREREG_stage3.md section 5). Final method: rule ft2, frame ratio, widest anchor."""
    F, FV = "U_ft2_ratio", "U_ft2"
    out = dict(final=F, verdicts={}, tables={})
    pct = lambda u, b: 100 * (u / b - 1)  # noqa: E731
    # ---- T-ARK-V (V routing, E2 protocol)
    if os.path.exists(f"{OUT}/v_s3.json"):
        V = json.load(open(f"{OUT}/v_s3.json"))
        R = V["rows"]
        G = V["groups"]
        out["tables"]["T-ARK-V"] = {g: {k: G[g][k] for k in ("dp2", "r0", "ft2", FV, "gt")} | dict(n=G[g]["n"])
                                    for g in G}
        out["verdicts"]["U2_ark_1.0x_not_worse"] = not_worse(G["arkit 1.0x"][FV], G["arkit 1.0x"]["dp2"])
        u4 = {}
        for g in ("arkit 1.5x", "arkit 2.0x"):
            rr = [r for r in R if f"{r['dataset']} {r['crop']}x" == g]
            u = np.array([r["metrics"][FV]["abs_rel"] for r in rr])
            b = np.array([r["metrics"]["dp2"]["abs_rel"] for r in rr])
            ci = _boot(lambda i: pct(u[i].mean(), b[i].mean()), [r["clip"].split("_", 1)[1] for r in rr])
            ch = pct(u.mean(), b.mean())
            ok = ch <= -10 and ci[1] < 0 and r3(G[g][FV]["delta1"]) >= r3(G[g]["dp2"]["delta1"]) \
                and r3(G[g][FV]["rmse"]) <= r3(G[g]["dp2"]["rmse"])
            u4[g] = dict(abs_rel_change_pct=ch, ci=ci, pass_=ok)
        out["verdicts"]["U4"] = u4
        out["verdicts"]["U4_pass"] = all(v["pass_"] for v in u4.values())
    # ---- T-ARK-Z (Z routing, PZ)
    if os.path.exists(f"{OUT}/z_s3.json"):
        Z = json.load(open(f"{OUT}/z_s3.json"))
        S = Z["summary"]
        keys = ("B0", "B1", "B2", "FT2", "E6", "TF", F, "U_ft2_all", "Uw_ft2_ratio", "O1")
        out["tables"]["T-ARK-Z"] = {g: {k: S[g].get(k) for k in keys} | dict(n=S[g]["n"]) for g in S}
        A = S["PZ-A arkit"]
        out["verdicts"]["U3_t1_vs_B0"] = [A[F]["t1_jump"], A["B0"]["t1_jump"], r3(A[F]["t1_jump"]) <= r3(A["B0"]["t1_jump"])]
        base = "B0" if A["B0"]["abs_rel"] <= A["B2"]["abs_rel"] else "B2"
        sq = [q for q in Z["seq"] if q["group"] == "PZ-A" and q["depth"]]
        u = np.array([q["depth"][F]["abs_rel"] for q in sq])
        b = np.array([q["depth"][base]["abs_rel"] for q in sq])
        ch = pct(u.mean(), b.mean())
        ci = _boot(lambda i: pct(u[i].mean(), b[i].mean()), [q["source"] for q in sq])
        out["verdicts"]["U5"] = dict(stronger_baseline=base, abs_rel_change_pct=ch, ci=ci,
                                     t1=[A[F]["t1_jump"], A["B2"]["t1_jump"]],
                                     pass_=ch <= -10 and ci[1] < 0 and A[F]["t1_jump"] < A["B2"]["t1_jump"])
    # ---- T-IFR (InFlux-Real, focal only)
    if os.path.exists(f"{OUT}/z_influxval.json"):
        Z = json.load(open(f"{OUT}/z_influxval.json"))
        rows = [r for r in Z["rows"] if not r["extrap"]]
        out["tables"]["T-IFR"] = {g: {k: v for k, v in G.items() if k in ("n", "n_videos", "B0", "B1", "FT2", "E6", "TF", F,
                                                                         "U_ft2_all", "Uw_ft2_ratio")}
                                  for g, G in Z["groups"].items()}
        out["tables"]["T-IFR_extrapolated_frames"] = int(sum(r["extrap"] for r in Z["rows"]))

        def med_ratio(sel, k, b):
            rr = [r for r in rows if sel(r)]
            uk = np.abs([r[k] for r in rr])
            ub = np.abs([r[b] for r in rr])
            ch = pct(np.median(uk), np.median(ub))
            ci = _boot(lambda i: pct(np.median(uk[i]), np.median(ub[i])), [r["video"] for r in rr])
            return dict(n=len(rr), method=100 * float(np.median(uk)), base=100 * float(np.median(ub)), change_pct=ch, ci=ci)
        narrow = med_ratio(lambda r: r["kind"] == "zoom" and r["hfov"] < 20, F, "B1")
        wide = med_ratio(lambda r: r["kind"] == "zoom" and r["hfov"] >= 40, F, "B1")
        out["verdicts"]["U6"] = dict(narrow=narrow, wide=wide,
                                     pass_=narrow["change_pct"] <= -10 and narrow["ci"][1] < 0
                                     and wide["method"] <= wide["base"] + 0.1)
        # V routing on the non-zoom videos (default route): clip focal = DP2 video focal unless FT2 clip median >= 1.15x
        vr = []
        for vid in sorted({r["video"] for r in rows if r["kind"] == "nozoom"}):
            rr = [r for r in Z["rows"] if r["video"] == vid]
            # rows hold e_k = f_k / f_gt - 1 per frame. f_video is constant over the clip, so
            # f_ft2_t / f_video = (1 + e_ft2_t) / (1 + e_B0_t); clip FT2 = median over the (<= 16) frames (DP2's rule)
            e_b0 = np.array([r["B0"] for r in rr])
            e_ft2 = np.array([r["FT2"] for r in rr])
            r_ft2 = float(np.median((1 + e_ft2) / (1 + e_b0)))
            e_v = (1 + e_b0) * r_ft2 - 1 if r_ft2 >= U.TAU else e_b0
            for r, ev in zip(rr, e_v):
                if not r["extrap"]:
                    vr.append(dict(video=vid, V=float(ev), B1=r["B1"], B0=r["B0"], Z=r[F]))
        if vr:
            mv, mb1 = 100 * np.median(np.abs([r["V"] for r in vr])), 100 * np.median(np.abs([r["B1"] for r in vr]))
            mz = 100 * np.median(np.abs([r["Z"] for r in vr]))
            out["verdicts"]["U2_ifr_nozoom"] = dict(n=len(vr), V=mv, B0=100 * np.median(np.abs([r["B0"] for r in vr])),
                                                    B1=mb1, pass_=bool(mv <= mb1 + 0.1))
            out["verdicts"]["U8_nozoom_declared_zoom"] = dict(Z=mz, B1=mb1, change_pct=pct(mz, mb1))
    # ---- T-IFS (InFlux++ Synth, depth; report only)
    if os.path.exists(f"{OUT}/z_influxsynth.json"):
        Z = json.load(open(f"{OUT}/z_influxsynth.json"))
        S = Z["summary"]
        out["tables"]["T-IFS"] = {g: {k: S[g].get(k) for k in ("B0", "B1", "B2", "FT2", "E6", "TF", F, "U_ft2_all", "O1")}
                                  | dict(n=S[g]["n"]) for g in S}
        sq = [q for q in Z["seq"] if q["depth"]]
        A = S["all all"]
        base = "B0" if A["B0"]["abs_rel"] <= A["B2"]["abs_rel"] else "B2"
        u = np.array([q["depth"][F]["abs_rel"] for q in sq])
        b = np.array([q["depth"][base]["abs_rel"] for q in sq])
        out["verdicts"]["U7"] = dict(stronger_baseline=base, abs_rel_change_pct=pct(u.mean(), b.mean()),
                                     ci=_boot(lambda i: pct(u[i].mean(), b[i].mean()), [q["source"] for q in sq]))
    print(json.dumps(out["verdicts"], indent=1, default=float))
    json.dump(out, open(f"{OUT}/final3_test.json", "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["v", "z", "select", "select3", "final3"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dict(v=part_v, z=part_z, select=part_select, select3=part_select3, final3=part_final3)[a.part](a)


if __name__ == "__main__":
    main()
