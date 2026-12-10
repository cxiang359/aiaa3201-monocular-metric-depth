"""Mode Z fallback calibration on dev (plan section 9; PREREG_stage2.md section 4).

Sequence-level gate (never per frame, to avoid new jumps): adopt the fused trajectory iff the weighted RMS of the
edge residuals after the solve is <= tau; otherwise the whole sequence keeps the per-frame DP2 focal (B1).
tau from {dev score quantiles 10..100 %, +inf, -inf}: among values with (i) every dev group (PZ-A arkit, PZ-A sun,
PZ-B bonn, PZ-D arkit) mean sequence focal error <= B1's, and (ii) <= 10 % of dev sequences worse than B1 by > 1 pp,
take the lowest dev mean focal error over PZ-A + PZ-B; -inf (never adopt = B1) always qualifies.
Then the final method (pre-registered rule): the lowest calibrated dev focal error among TF and the learned runs,
ties (within 0.1 pp) to the simpler one (TF < L1 < L2 < L3). Writes calib_<name>.json and final_choice.json.

    env/bin/python code/part3/geoanchor/calibrate_z.py --runs z_l1_s0 z_l2_s0 z_l3_s0
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_eval_z import RUNS, apply_calib, baselines, focal_metrics, learned_x, run_tf  # noqa: E402
from train_z import load  # noqa: E402


def calibrate(name, x, rms, d, B1):
    meta = d["meta"]
    grp = np.array([f"{m['group']} {m['dataset']}" for m in meta])
    is_d = np.array([m["group"] == "PZ-D" for m in meta])
    e1 = focal_metrics(B1, d)["per_seq"]
    r = rms.numpy()
    cands = sorted(set(np.quantile(r, np.linspace(0.1, 1.0, 10)).tolist())) + [float("inf"), float("-inf")]
    curve = []
    for tau in cands:
        xx, ad = apply_calib(x, rms, B1, dict(tau=tau))
        e = focal_metrics(xx, d)["per_seq"]
        groups_ok = all(e[grp == g].mean() <= e1[grp == g].mean() + 1e-12 for g in set(grp))
        worse = float(np.mean(e > e1 + 0.01))
        curve.append(dict(tau=tau, coverage=float(ad.double().mean()), dev_focal=float(e[~is_d].mean()),
                          groups_ok=bool(groups_ok), worse_rate=worse,
                          group_focal={g: float(e[grp == g].mean()) for g in sorted(set(grp))}))
    ok = [c for c in curve if c["groups_ok"] and c["worse_rate"] <= 0.10]
    best = min(ok, key=lambda c: (round(c["dev_focal"], 6), -c["tau"]))
    out = dict(name=name, tau=best["tau"], dev_focal=best["dev_focal"], coverage=best["coverage"],
               worse_rate=best["worse_rate"], dev_focal_B1=float(e1[~is_d].mean()), curve=curve)
    json.dump(out, open(f"{RUNS}/calib_{name}.json", "w"), indent=1, default=str)
    print(f"{name}: tau {best['tau']:.4g} coverage {100 * best['coverage']:.0f}% dev focal {100 * best['dev_focal']:.2f}% "
          f"(B1 {100 * out['dev_focal_B1']:.2f}%) worse {100 * best['worse_rate']:.1f}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    d = load("dev")
    B1 = baselines(d)["B1"]
    tf = json.load(open(f"{RUNS}/select_tf.json"))["config"]
    res = {"TF": calibrate("TF", *run_tf(d, tf), d, B1)}
    for r in a.runs:
        res[r] = calibrate(r, *learned_x(r, d), d, B1)
    order = ["TF"] + sorted(a.runs, key=lambda r: int(r.split("_l")[1][0]) if "_l" in r else 9)
    best = min(order, key=lambda k: (round(res[k]["dev_focal"], 3), order.index(k)))
    json.dump(dict(method=best, dev_focal={k: res[k]["dev_focal"] for k in order}),
              open(f"{RUNS}/final_choice.json", "w"), indent=1)
    print(f"final method (dev rule): {best}", flush=True)


if __name__ == "__main__":
    main()
