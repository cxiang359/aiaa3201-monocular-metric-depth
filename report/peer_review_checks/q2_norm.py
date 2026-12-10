"""Q2: is the A3 vs VDA comparison sensitive to the normalization rule? Adjacent pairs, common fg mask."""
import os, sys, json, numpy as np
sys.path.insert(0, "part3"); import common as C
S = sys.argv[1]
raw = {"DA V2-S": C.load_depth(C.DA2_RAW), "A2": C.load_depth("results/raw/p3_a_A2/depth.npz"),
       "A3": C.load_depth("results/raw/p3_a_A3/depth.npz"), "VDA-S": C.load_depth(C.VDA_RAW)}
_, hi_da = C.norm_range(C.DA2_KEY); _, hi_v = C.norm_range(C.VDA_KEY)
fg = C.fg_masks(raw["DA V2-S"] / hi_da) & C.fg_masks(raw["VDA-S"] / hi_v)
rules = {
  "protocol (A2/A3 use DA V2 p98; VDA own)": {"DA V2-S": hi_da, "A2": hi_da, "A3": hi_da, "VDA-S": hi_v},
  "each method own clip p98": {k: float(np.percentile(v, 98)) for k, v in raw.items()},
  "each method own fg median": {k: float(np.median(v[fg])) for k, v in raw.items()},
  "each method own fg p95": {k: float(np.percentile(v[fg], 95)) for k, v in raw.items()},
}
out = {}
for fname in os.environ.get("FLOWS", "farneback,dis").split(","):
    z = np.load(f"{S}/{fname}.npz"); xx, yy, MX, MY, OK = C.geometry(z["fw"], z["bw"])
    n = len(raw["A3"])
    ms = []
    for t in range(n - 1):
        m = OK[t] & fg[t] & (C.remap(fg[t + 1].astype(np.float32), MX[t], MY[t], True) > 0.5)
        ms.append(m)
    for rule, div in list(rules.items()) + [("unit-free: 2|a-b|/(a+b)", None)]:
        for k, d in raw.items():
            tot = cnt = 0
            for t in range(n - 1):
                a = d[t][ms[t]]; b = C.remap(d[t + 1], MX[t], MY[t])[ms[t]]
                e = np.abs(a - b) / div[k] if div else 2 * np.abs(a - b) / np.maximum(a + b, 1e-6)
                tot += e.sum(); cnt += e.size
            out[f"{fname}|{rule}|{k}"] = tot / cnt
for key, v in out.items(): print(f"{key}: {v:.4f}")
json.dump({k: float(v) for k, v in out.items()}, open(f"{S}/q2_norm.json", "w"), indent=1)
