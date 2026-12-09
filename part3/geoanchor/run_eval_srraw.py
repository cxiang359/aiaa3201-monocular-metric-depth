"""SR-RAW real optical-zoom blind test (PREREG_stage2.md section 7). Focal only (no depth GT). Every method and the
dev calibration are the frozen stage-2 ones; nothing is fitted here.

Per image e = f / f_gt - 1; groups by the 35 mm-equivalent focal of the image: short < 50, mid 50-99, long >= 100,
pooled. Main statistic (E6's): median |e|; also signed median and share of |e| > 25 %. Bootstrap: sequences resampled
with replacement (10000, seed 0), statistic recomputed on the pooled images of the drawn sequences.

    env/bin/python code/part3/geoanchor/run_eval_srraw.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import MANIFESTS  # noqa: E402
from run_eval_z import RUNS, apply_calib, baselines, learned_x, run_tf  # noqa: E402
from train_z import load  # noqa: E402

BINS = (("short <50mm", 0, 50), ("mid 50-99mm", 50, 100), ("long >=100mm", 100, 1e9), ("pooled", 0, 1e9))
RUNS_L = ("z_l1_s0", "z_l2_s0", "z_l3_s0")


def main():
    d = load("srraw")
    man = {c["name"]: c for c in json.load(open(f"{MANIFESTS}/z_srraw.json"))}
    X = baselines(d)
    tf = json.load(open(f"{RUNS}/select_tf.json"))["config"]
    x, rms = run_tf(d, tf)
    X["TF"], _ = apply_calib(x, rms, X["B1"], json.load(open(f"{RUNS}/calib_TF.json")))
    for r in RUNS_L:
        x, rms = learned_x(r, d)
        X[r], _ = apply_calib(x, rms, X["B1"], json.load(open(f"{RUNS}/calib_{r}.json")))
    final = json.load(open(f"{RUNS}/final_choice.json"))["method"]
    methods = ["B0", "B1", "FT2", "E6", "TF", *RUNS_L]
    seq_of, mm, err = [], [], {k: [] for k in methods}
    for n, m in enumerate(d["meta"]):
        fr = man[m["name"]]["frames"]
        for t in range(m["T"]):
            seq_of.append(n)
            mm.append(fr[t]["focal_mm"])
            for k in methods:
                err[k].append(float(np.expm1(X[k][n, t] - d["gt"][n, t])))
    seq_of, mm = np.array(seq_of), np.array(mm)
    err = {k: np.array(v) for k, v in err.items()}
    out = dict(final=final, n_sequences=len(d["meta"]), n_images=int(len(mm)), groups={}, bootstrap={}, verdicts={})
    for name, lo, hi in BINS:
        sel = (mm >= lo) & (mm < hi)
        out["groups"][name] = dict(n=int(sel.sum()), **{k: dict(abs_median=float(np.median(np.abs(err[k][sel]))) * 100,
                                                               signed_median=float(np.median(err[k][sel])) * 100,
                                                               over25=float(np.mean(np.abs(err[k][sel]) > 0.25)))
                                                         for k in methods})
    rng = np.random.default_rng(0)
    seqs = np.unique(seq_of)
    pos = {s: np.flatnonzero(seq_of == s) for s in seqs}
    draws = [np.concatenate([pos[s] for s in rng.choice(seqs, len(seqs))]) for _ in range(10000)]
    for name, lo, hi in BINS:
        sel = (mm >= lo) & (mm < hi)
        for k in (final, "TF", "FT2", "E6"):
            for base in ("B1", "E6"):
                if k == base:
                    continue
                pt = np.median(np.abs(err[k][sel])) / np.median(np.abs(err[base][sel])) - 1
                bs = []
                for idx in draws:
                    s2 = idx[sel[idx]]
                    bs.append(np.median(np.abs(err[k][s2])) / np.median(np.abs(err[base][s2])) - 1)
                out["bootstrap"][f"{name} {k} vs {base}"] = [float(pt), float(np.percentile(bs, 2.5)),
                                                              float(np.percentile(bs, 97.5))]
    G = out["groups"]
    ch = lambda g, k, b: 100 * (G[g][k]["abs_median"] / G[g][b]["abs_median"] - 1)  # noqa: E731
    out["verdicts"] = dict(
        final_method=final,
        ZV1_pooled_vs_dp2_pct=ch("pooled", final, "B1"), ZV1_pass=ch("pooled", final, "B1") <= -30,
        ZV2_long_vs_dp2_pct=ch("long >=100mm", final, "B1"), ZV2_pass=ch("long >=100mm", final, "B1") <= -10,
        ZV2_long_vs_e6_pct=ch("long >=100mm", final, "E6"),
        ZV3_per_bin={g: round(G[g][final]["abs_median"] - G[g]["B1"]["abs_median"], 2) for g, *_ in BINS[:3]},
        ZV3_pass=all(G[g][final]["abs_median"] <= G[g]["B1"]["abs_median"] + 0.1 for g, *_ in BINS[:3]))
    print(f"SR-RAW train split: {out['n_sequences']} sequences, {out['n_images']} images; final method {final}")
    for g, *_ in BINS:
        print(f"{g:13s} n={G[g]['n']:4d}  " + "  ".join(
            f"{k} {G[g][k]['abs_median']:5.1f} ({G[g][k]['signed_median']:+5.1f}, >25% {G[g][k]['over25']:.2f})" for k in methods))
    for k, v in out["bootstrap"].items():
        print(f"  {k}: {100 * v[0]:+.1f}% [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]")
    print(json.dumps(out["verdicts"], indent=1))
    json.dump(out, open(f"{RUNS}/srraw_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
