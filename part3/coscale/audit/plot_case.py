"""Render one authorized Round 5 case from locally restored arrays and a CSV seal."""
import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the coscale package importable
from coscale.variants import FROM_LEGACY
canon = lambda m: FROM_LEGACY.get(m, m)  # archived files use the legacy method keys (E12d, E0_H+, ...)

METHODS = ("dp2_hplus", "coscale_s", "coscale_sv", "coscale", "coscale_lr")
a = argparse.ArgumentParser(description=__doc__)
a.add_argument("--rgb", type=Path, required=True)
a.add_argument("--truth-m", type=Path, required=True, help="2-D optical-axis depth in meters (.npy)")
a.add_argument("--valid", type=Path, required=True, help="Official 2-D evaluation mask (.npy)")
a.add_argument("--arrays", type=Path, required=True)
a.add_argument("--seal", type=Path, required=True, help="sealed.csv including local file paths")
a.add_argument("--image-id", required=True)
a.add_argument("--cap", type=float, choices=(80., 100., 350.), required=True)
a.add_argument("--out", type=Path, required=True)
args = a.parse_args()
truth = np.load(args.truth_m, allow_pickle=False)
valid = np.load(args.valid, allow_pickle=False).astype(bool)
with Image.open(args.rgb) as im:
    rgb = np.asarray(im.convert("RGB"))
if truth.ndim != 2 or rgb.shape[:2] != truth.shape or valid.shape != truth.shape:
    raise ValueError("RGB, truth and mask must have the same native geometry")
valid &= np.isfinite(truth) & (truth >= .001) & (truth <= args.cap)
if not valid.any():
    raise ValueError("No valid truth pixels")
with args.seal.open(newline="", encoding="utf-8") as f:
    records = [r for r in csv.DictReader(f) if r["image_id"] == args.image_id]
by_method = {canon(r["method"]): r for r in records}
if len(records) != len(by_method):
    raise ValueError("Duplicate seal entries")
raw, scored = {}, {}
for method in METHODS:
    entry = by_method[method]
    path = args.arrays / Path(entry["path"]).name
    z = np.asarray(np.load(path, allow_pickle=False), dtype="<f8", order="C")
    if z.shape != truth.shape or hashlib.sha256(z.tobytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Shape or seal mismatch: {method}")
    raw[method] = z
    scored[method] = np.clip(np.nan_to_num(z, nan=.001, posinf=args.cap, neginf=.001), .001, args.cap)
errors = {m: abs(scored[m] - truth) for m in ("dp2_hplus", "coscale", "coscale_lr")}
ceiling = max(.001, float(np.nanpercentile(np.concatenate([e[valid] for e in errors.values()]), 95)))
depth_max = args.cap
fig, ax = plt.subplots(2, 5, figsize=(18, 8), constrained_layout=True)
for x in ax.flat: x.axis("off")
ax[0,0].imshow(rgb); ax[0,0].set_title("RGB")
dm = ax[0,1].imshow(np.where(valid,truth,np.nan),cmap="viridis",vmin=0,vmax=depth_max)
ax[0,1].set_title("Truth (valid)")
for slot, method in enumerate(("dp2_hplus", "coscale_s", "coscale"), 2):
    ax[0,slot].imshow(scored[method],cmap="viridis",vmin=0,vmax=depth_max)
    ax[0,slot].set_title(method)
ax[1,0].imshow(scored["coscale_lr"],cmap="viridis",vmin=0,vmax=depth_max)
ax[1,0].set_title("coscale_lr")
for slot,(method,error) in enumerate(errors.items(),1):
    em=ax[1,slot].imshow(np.where(valid,error,np.nan),cmap="magma",vmin=0,vmax=ceiling)
    ax[1,slot].set_title("Absolute error: "+method)
base, new=raw["coscale_sv"],raw["coscale"]
changed=(base!=new)&~(np.isnan(base)&np.isnan(new))
ax[1,4].imshow(np.where(changed,np.where(valid,2,1),0),cmap="inferno",vmin=0,vmax=2)
ax[1,4].set_title("CoScale-SV -> CoScale changes: outside / inside mask")
fig.colorbar(dm,ax=[*ax[0,1:],ax[1,0]],label="Depth (m)",shrink=.55)
fig.colorbar(em,ax=list(ax[1,1:4]),label="Error (m); clipped at pooled p95",shrink=.55)
fig.suptitle(args.image_id)
fig.savefig(args.out,dpi=144)
