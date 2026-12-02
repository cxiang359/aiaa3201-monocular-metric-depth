"""Q1: does A2 keep a real, known depth change? Inject a synthetic scale ramp into DA V2 output, run A2.

DA V2 output u_t is multiplied by r_t (a known 'approach' signal, uniform over the image), then A2 is fitted
with the same settings as run_a.py. Retained share = slope of mean log(y_inj / y_ref) over time against log r_t,
where y_ref is A2 on the unmodified input. 1.0 = the change is kept, 0.0 = it is removed as flicker.
"""
import sys, json, numpy as np, torch
sys.path.insert(0, "part3"); sys.path.insert(0, "part3/improve_a")
import common as C
from run_a import build_pairs, solve_field, apply_field
S = sys.argv[1]; DEV = "cuda" if torch.cuda.is_available() else "cpu"
rgb = C.load_frames(); n, h, w, _ = rgb.shape
lo, hi = C.norm_range(C.DA2_KEY); u0 = (C.load_depth(C.DA2_RAW) - lo) / (hi - lo)
z = np.load(f"{S}/farneback.npz"); fw, bw = z["fw"], z["bw"]
xx, yy, MX, MY, OK = C.geometry(fw, bw)
fg = C.fg_masks(u0)
t = np.arange(n)
ramps = {"slow +15% over 70 frames": np.log(1.15) * t / (n - 1),
         "fast +15% within frames 30-39": np.log(1.15) * np.clip((t - 30) / 9, 0, 1),
         "fast +30% within frames 30-39": np.log(1.30) * np.clip((t - 30) / 9, 0, 1)}
def run(u, ks):
    torch.manual_seed(0)
    pairs = build_pairs(u, fg, fw, OK, xx, yy, ks, 4000, np.random.default_rng(0))
    G, beta, _ = solve_field(pairs, n, h, w, 6, 10, 1.0, 1.0, 1500, 0.01, DEV)
    return apply_field(u, G, beta, DEV)[0]
out = {}
for ks in ([1, 5], [1]):
    ref = run(u0, ks)
    for name, lr in ramps.items():
        y = run(u0 * np.exp(lr)[:, None, None], ks)
        m = fg
        obs = np.array([np.median(np.log(np.maximum(y[i][m[i]], 1e-4) / np.maximum(ref[i][m[i]], 1e-4))) for i in range(n)])
        obs -= obs.mean(); inj = lr - lr.mean()
        kept = float(np.dot(obs, inj) / np.dot(inj, inj))
        out[f"ks={ks}|{name}"] = {"retained_share": kept, "observed_total_change_pct": float(100 * (np.exp(obs[-1] - obs[0]) - 1)),
                                  "injected_total_change_pct": float(100 * (np.exp(lr[-1] - lr[0]) - 1))}
        print(ks, name, out[f"ks={ks}|{name}"], flush=True)
json.dump(out, open(f"{S}/q1_inject.json", "w"), indent=1)
