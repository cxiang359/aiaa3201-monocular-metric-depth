"""Q6: is the inter-frame edge-F1 drop caused by the per-frame shift beta? Fit A2 (6x10) with beta frozen at 0."""
import os, sys, numpy as np, torch
sys.path.insert(0, "part3"); sys.path.insert(0, "part3/improve_a")
import common as C
import run_a
from run_a import build_pairs, apply_field, fidelity
S = sys.argv[1]
DEV = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
rgb = C.load_frames(); n, h, w, _ = rgb.shape
lo, hi = C.norm_range(C.DA2_KEY); u = (C.load_depth(C.DA2_RAW) - lo) / (hi - lo)
z = np.load(f"{S}/farneback.npz"); fw, bw = z["fw"], z["bw"]
xx, yy, MX, MY, OK = C.geometry(fw, bw)
pairs = build_pairs(u, C.fg_masks(u), fw, OK, xx, yy, [1, 5], 4000, np.random.default_rng(0))
orig_zeros = torch.zeros
def solve_scale_only(pairs, n, h, w, gh, gw, lam_s, lam_t, steps, lr, dev):
    # same as run_a.solve_field, but beta is a constant zero tensor (not optimized)
    real_adam = torch.optim.Adam
    torch.optim.Adam = lambda params, lr: real_adam([params[0]], lr=lr)
    try:
        return run_a.solve_field(pairs, n, h, w, gh, gw, lam_s, lam_t, steps, lr, dev)
    finally:
        torch.optim.Adam = real_adam
G, beta, _ = solve_scale_only(pairs, n, h, w, 6, 10, 1.0, 1.0, 1500, 0.01, DEV)
assert float(beta.abs().max()) == 0.0
y, _ = apply_field(u, G, beta, DEV)
print("scale-only", fidelity(y, u, 0.05))
C.save_depth(f"{S}/A2_scaleonly/depth.npz", y * (hi - lo) + lo)
