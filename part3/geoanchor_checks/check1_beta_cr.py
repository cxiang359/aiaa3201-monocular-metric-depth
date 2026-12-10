"""GeoAnchor check 1 (part3/geoanchor_checks/PREREG.md): does Depth Pro 2's focal head still fail when a centre
crop is upscaled back to full size (real digital zoom), or only when the crop is left small (our E2-E7 protocol)?

  infer   (server, GPU): per dev frame, zoom z in {1, 1.5, 2, 3}, modes C (crop, no resize), CR-cubic and
          CR-linear (crop, resize back to the original size) -> Depth Pro 2 focal (px), frame mode.
  analyze (local): beta = slope of log g on log z per clip, g = median_t(f_pred / short side); signed focal error
          median(f_pred) / f_true - 1 with f_true = f_gt (C) or z * f_gt (CR); PREREG decision on ARKitScenes CR-cubic.

    # server
    cd ~/p3_gap && env/bin/python code/part3/geoanchor_checks/check1_beta_cr.py infer \
        --pack ~/p3_data/e0_pack --data ~/p3_data --out ~/p3_gap/geoanchor/check1_raw.json
    # local
    python part3/geoanchor_checks/check1_beta_cr.py analyze --raw <copied json> \
        --out results/figures/part3/geoanchor_checks/check1
"""
import argparse
import json
import os
import time

import numpy as np

ZOOMS = (1.0, 1.5, 2.0, 3.0)
MODES = ("C", "CR-cubic", "CR-linear")
DATASETS = ("arkit", "tum", "eth3d")


def zoom_image(img, z, mode):
    import cv2
    H, W = img.shape[:2]
    if z == 1.0:
        return img
    w, h = int(round(W / z)), int(round(H / z))
    x0, y0 = (W - w) // 2, (H - h) // 2
    c = img[y0:y0 + h, x0:x0 + w]
    if mode == "C":
        return c.copy()
    interp = dict(**{"CR-cubic": cv2.INTER_CUBIC, "CR-linear": cv2.INTER_LINEAR})[mode]
    return cv2.resize(c, (W, H), interpolation=interp)


def infer(a):
    import cv2
    import torch
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms(a.model)
    model = model.to("cuda").eval()
    dev = next(model.parameters()).device
    man = [c for c in json.load(open(f"{a.pack}/manifest.json")) if c["dataset"] in DATASETS]
    rows = []
    t0 = time.time()
    for c in man:
        root = a.data if c["dataset"] == "arkit" else a.pack
        for fr in c["frames"]:
            img = cv2.imread(os.path.join(root, fr["rgb"]), cv2.IMREAD_COLOR)[..., ::-1].copy()
            for z in ZOOMS:
                for mode in (MODES[:1] if z == 1.0 else MODES):
                    x = zoom_image(img, z, mode)
                    with torch.no_grad():
                        f = float(model.fov.focal_length_px(transform(x).to(dev)[None]))
                    for m in (MODES if z == 1.0 else (mode,)):  # z = 1: all modes are the same image
                        rows.append(dict(clip=c["name"], dataset=c["dataset"], key=str(fr["key"]), z=z, mode=m,
                                         f_pred=f, f_gt=float(fr["K"][0]), h=int(x.shape[0]), w=int(x.shape[1])))
        print(f"{c['name']}: {len(c['frames'])} frames, {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(model=a.model, zooms=ZOOMS, modes=MODES, rows=rows), open(a.out, "w"))


def analyze(a):
    d = json.load(open(a.raw))
    rows = d["rows"]
    clips = sorted({(r["dataset"], r["clip"]) for r in rows})
    per = []
    for ds, cl in clips:
        for mode in MODES:
            R = [r for r in rows if r["clip"] == cl and r["mode"] == mode]
            lz, lg, err = [], [], {}
            for z in ZOOMS:
                Z = [r for r in R if r["z"] == z]
                g = np.median([r["f_pred"] / min(r["h"], r["w"]) for r in Z])
                lz.append(np.log(z))
                lg.append(np.log(g))
                ftrue = np.array([r["f_gt"] * (1.0 if mode == "C" else z) for r in Z])
                fp = np.array([r["f_pred"] for r in Z])
                err[str(z)] = float(100 * (np.median(fp / ftrue) - 1))
            beta = float(np.polyfit(lz, lg, 1)[0])
            per.append(dict(dataset=ds, clip=cl, mode=mode, beta=beta, err_pct=err))
    summary = {}
    for ds in DATASETS:
        for mode in MODES:
            P = [p for p in per if p["dataset"] == ds and p["mode"] == mode]
            if not P:
                continue
            summary[f"{ds}|{mode}"] = dict(
                clips=len(P), beta_median=float(np.median([p["beta"] for p in P])),
                beta_min=float(np.min([p["beta"] for p in P])), beta_max=float(np.max([p["beta"] for p in P])),
                err_median_pct={str(z): float(np.median([p["err_pct"][str(z)] for p in P])) for z in ZOOMS})
    ark = summary["arkit|CR-cubic"]
    c_beta = ark["beta_median"] < 0.7
    c_err = ark["err_median_pct"]["2.0"] <= -15.0
    verdict = dict(beta_below_0_7=bool(c_beta), err_2x_at_most_minus15=bool(c_err), passed=bool(c_beta and c_err))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model=d["model"], summary=summary, verdict=verdict, per_clip=per), open(f"{a.out}/check1.json", "w"),
              indent=1)
    print(f"{'dataset|mode':22s} n  beta med [min,max]      err% at z=" + " / ".join(str(z) for z in ZOOMS))
    for k, s in summary.items():
        print(f"{k:22s} {s['clips']:2d} {s['beta_median']:+.3f} [{s['beta_min']:+.2f},{s['beta_max']:+.2f}]   "
              + " / ".join(f"{s['err_median_pct'][str(z)]:+6.1f}" for z in ZOOMS))
    print("verdict (ARKitScenes, CR-cubic):", verdict)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--pack", default=os.path.expanduser("~/p3_data/e0_pack"))
    i.add_argument("--data", default=os.path.expanduser("~/p3_data"))
    i.add_argument("--model", default="depthpro2-h")
    i.add_argument("--out", default=os.path.expanduser("~/p3_gap/geoanchor/check1_raw.json"))
    n = sub.add_parser("analyze")
    n.add_argument("--raw", required=True)
    n.add_argument("--out", default="results/figures/part3/geoanchor_checks/check1")
    a = ap.parse_args()
    infer(a) if a.cmd == "infer" else analyze(a)


if __name__ == "__main__":
    main()
