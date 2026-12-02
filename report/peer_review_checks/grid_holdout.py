"""Q5: does a finer scale grid correct regional flicker or fit flow noise?

Fit the A2 scale field (same solver as part3/improve_a/run_a.py) on Farneback correspondences
(k = 1, 5) whose source pixel lies in the 'train' squares of an 8x8-px checkerboard. Evaluate the
flow-compensated error on
  - train vs held-out squares,
  - Farneback (the fitting flow) vs DIS (an independent OpenCV flow; RAFT weights could not be downloaded here),
  - k = 1, 5 (used in the fit) vs k = 10, 20 (never used).
A grid that only fits Farneback noise improves the train/Farneback numbers but not the
held-out/RAFT/k=10 numbers. The same grids are also fitted to VDA-S as a control.

Run from the repository root:
    python <this file> <scratch dir with farneback.npz and dis.npz>
"""
import json, os, sys, time
import numpy as np, torch

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "part3"))
sys.path.insert(0, os.path.join(ROOT, "part3", "improve_a"))
import common as C  # noqa: E402
from run_a import bilinear_index, solve_field, apply_field, fidelity  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
S = sys.argv[1]
GRIDS = [(1, 1), (2, 4), (3, 5), (6, 10), (12, 20), (24, 40)]
EVAL_KS = [1, 5, 10, 20]
FIT_KS = [1, 5]
PER_PAIR, STEPS, LR, LAM = 4000, 1500, 0.01, 1.0
BLOCK = 8

rgb = C.load_frames()
n, h, w, _ = rgb.shape
methods = {}
for key, path in [(C.DA2_KEY, C.DA2_RAW), (C.VDA_KEY, C.VDA_RAW)]:
    lo, hi = C.norm_range(key)
    methods[key] = (C.load_depth(path) - lo) / (hi - lo)
fg = C.fg_masks(methods[C.DA2_KEY]) & C.fg_masks(methods[C.VDA_KEY])  # common foreground, as in temporal_eval
yy_, xx_ = np.mgrid[0:h, 0:w]
train_sq = ((xx_ // BLOCK + yy_ // BLOCK) % 2 == 0)

flows = {}
FLOWS = os.environ.get("FLOWS", "farneback,dis").split(",")
for name in FLOWS:
    z = np.load(os.path.join(S, f"{name}.npz"))
    fw, bw = z["fw"], z["bw"]
    xx, yy, MX, MY, OK = C.geometry(fw, bw)
    flows[name] = (fw, OK, xx, yy)


def fit_pairs(u, fw, OK, xx, yy, rng):
    T0, T1, A, B, P0, P1 = [], [], [], [], [], []
    for k in FIT_KS:
        for t in range(n - k):
            cx, cy, m = C.chain(fw, OK, t, k, xx, yy) if k > 1 else (xx + fw[t][..., 0], yy + fw[t][..., 1], OK[t])
            m = m & fg[t] & train_sq & (C.remap(fg[t + k].astype(np.float32), cx, cy, True) > 0.5)
            idx = np.flatnonzero(m)
            if len(idx) < 200:
                continue
            idx = rng.choice(idx, min(PER_PAIR, len(idx)), replace=False)
            py, px = np.divmod(idx, w)
            T0.append(np.full(len(idx), t)); T1.append(np.full(len(idx), t + k))
            A.append(u[t].ravel()[idx]); B.append(C.remap(u[t + k], cx, cy).ravel()[idx])
            P0.append(np.stack([px, py], 1).astype(np.float32))
            P1.append(np.stack([cx.ravel()[idx], cy.ravel()[idx]], 1))
    cat = np.concatenate
    return dict(t0=cat(T0), t1=cat(T1), a=cat(A), b=cat(B), p0=cat(P0), p1=cat(P1))


# ---- fit every grid on both methods (Farneback, train squares only)
outputs, logs = {}, {}
fwF, OKF, xxF, yyF = flows["farneback"]
for key, u in methods.items():
    pairs = fit_pairs(u, fwF, OKF, xxF, yyF, np.random.default_rng(0))
    outputs[(key, "input")] = u
    for gh, gw in GRIDS:
        t0 = time.time()
        torch.manual_seed(0)
        G, beta, _ = solve_field(pairs, n, h, w, gh, gw, 0.0 if (gh, gw) == (1, 1) else LAM, LAM, STEPS, LR, DEV)
        y, _ = apply_field(u, G, beta, DEV)
        outputs[(key, f"{gh}x{gw}")] = y
        fid = fidelity(y, u, 0.05)
        logs[f"{key}|{gh}x{gw}"] = {"solve_s": time.time() - t0, **fid}
        print(key, gh, gw, f"{time.time() - t0:.1f}s", fid, flush=True)

# ---- evaluate: flow x k x region, all valid pixels
res = {}
for fname, (fw, OK, xx, yy) in flows.items():
    for k in EVAL_KS:
        acc = {}
        for t in range(n - k):
            cx, cy, m = C.chain(fw, OK, t, k, xx, yy) if k > 1 else (xx + fw[t][..., 0], yy + fw[t][..., 1], OK[t])
            m = m & fg[t] & (C.remap(fg[t + k].astype(np.float32), cx, cy, True) > 0.5)
            for region, rm in [("train", train_sq), ("heldout", ~train_sq)]:
                mm = m & rm
                if mm.sum() < 200:
                    continue
                for (key, var), y in outputs.items():
                    e = np.abs(y[t][mm] - C.remap(y[t + k], cx, cy)[mm])
                    s = acc.setdefault((key, var, region), [0.0, 0])
                    s[0] += float(e.sum()); s[1] += int(mm.sum())
        for (key, var, region), (tot, cnt) in acc.items():
            res[f"{key}|{var}|{fname}|k={k}|{region}"] = tot / cnt
        print("eval", fname, k, flush=True)

json.dump({"results": res, "fit_logs": logs, "settings": {"grids": GRIDS, "fit_ks": FIT_KS, "eval_ks": EVAL_KS,
           "block_px": BLOCK, "per_pair": PER_PAIR, "steps": STEPS, "lr": LR, "lam_s": LAM, "lam_t": LAM}},
          open(os.path.join(S, "grid_holdout.json"), "w"), indent=1)

# ---- table: % of error removed relative to the uncorrected input, per setting
for key in methods:
    print(f"\n## {key}: error removed vs input (%)")
    cols = [(f, k, r) for f in FLOWS for k in EVAL_KS for r in ["train", "heldout"]]
    print("grid | " + " | ".join(f"{f[:4]} k{k} {r[:4]}" for f, k, r in cols))
    for gh, gw in GRIDS:
        row = []
        for f, k, r in cols:
            base = res[f"{key}|input|{f}|k={k}|{r}"]
            row.append(f"{100 * (1 - res[f'{key}|{gh}x{gw}|{f}|k={k}|{r}'] / base):5.1f}")
        print(f"{gh}x{gw} | " + " | ".join(row))
