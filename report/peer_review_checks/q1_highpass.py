"""Q1 follow-up: planned fix 'correct only fast changes'. Fit A2 as usual, then keep only the temporally
high-pass part of the correction (G minus its centred moving average over W frames); optionally drop beta.
Reports retention of injected scale ramps and saves the real-input variants for temporal_eval."""
import sys, json, numpy as np, torch
sys.path.insert(0, "part3"); sys.path.insert(0, "part3/improve_a")


def uniform_filter1d(x, W, axis=0, mode="nearest"):
    """Centred moving average over W frames along axis 0, edge-replicated (same as scipy mode='nearest')."""
    x = np.asarray(x, np.float64); a = W // 2
    pad = np.concatenate([np.repeat(x[:1], a, 0), x, np.repeat(x[-1:], W - 1 - a, 0)], 0)
    c = np.cumsum(np.concatenate([np.zeros_like(x[:1]), pad], 0), 0)
    return ((c[W:] - c[:-W]) / W).astype(np.float32)
import common as C
from run_a import build_pairs, solve_field, apply_field
S = sys.argv[1]; DEV = "cuda"
rgb = C.load_frames(); n, h, w, _ = rgb.shape
lo, hi = C.norm_range(C.DA2_KEY); u0 = (C.load_depth(C.DA2_RAW) - lo) / (hi - lo)
z = np.load(f"{S}/farneback.npz"); fw, bw = z["fw"], z["bw"]
xx, yy, MX, MY, OK = C.geometry(fw, bw); fg = C.fg_masks(u0); t = np.arange(n)
ramps = {"none": np.zeros(n), "slow +15% over 70 frames": np.log(1.15) * t / (n - 1),
         "fast +15% within frames 30-39": np.log(1.15) * np.clip((t - 30) / 9, 0, 1)}
variants = {"A2 (current)": (None, True), "hp W=9": (9, True), "hp W=15": (15, True),
            "hp W=15, no shift": (15, False), "no shift": (None, False)}
def fit(u):
    torch.manual_seed(0)
    pairs = build_pairs(u, fg, fw, OK, xx, yy, [1, 5], 4000, np.random.default_rng(0))
    G, beta, _ = solve_field(pairs, n, h, w, 6, 10, 1.0, 1.0, 1500, 0.01, DEV)
    return G.cpu().numpy(), beta.cpu().numpy()
def apply(u, G, beta, W, keep_beta):
    if W:
        G = G - uniform_filter1d(G, W, axis=0, mode="nearest"); beta = beta - uniform_filter1d(beta, W, mode="nearest")
    if not keep_beta:
        beta = np.zeros_like(beta)
    return apply_field(u, torch.as_tensor(G, device=DEV), torch.as_tensor(beta, device=DEV, dtype=torch.float32), DEV)[0]
fits = {name: fit(u0 * np.exp(r)[:, None, None]) for name, r in ramps.items()}
ref = {v: apply(u0, *fits["none"], *cfg) for v, cfg in variants.items()}
out = {}
for v, cfg in variants.items():
    for name, r in ramps.items():
        if name == "none":
            continue
        y = apply(u0 * np.exp(r)[:, None, None], *fits[name], *cfg)
        obs = np.array([np.median(np.log(np.maximum(y[i][fg[i]], 1e-4) / np.maximum(ref[v][i][fg[i]], 1e-4))) for i in range(n)])
        obs -= obs.mean(); inj = r - r.mean()
        out[f"{v}|{name}"] = float(np.dot(obs, inj) / np.dot(inj, inj))
        print(v, "|", name, "| retained", round(out[f"{v}|{name}"], 3), flush=True)
    C.save_depth(f"{S}/hp/{v.replace(' ', '_').replace(',', '').replace('=', '')}/depth.npz", ref[v] * (hi - lo) + lo)
json.dump(out, open(f"{S}/q1_highpass.json", "w"), indent=1)
