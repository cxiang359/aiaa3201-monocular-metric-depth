"""Baseline B3 on Mode Z sequences: the frozen stage-1b GeoAnchor V v2 (one calibrated focal per sequence).

Reuses V's own pipeline unchanged: a V-format raw npz (video-mode inverse depth, the video mode's shared focal as f0)
-> precompute.geo_features.one -> geoanchor.features.clip_features -> runs/v2 model -> runs/v2/calib.json fallback.
Output: z_vfocal_<split>.json {sequence: focal px}.

    env/bin/python code/part3/geoanchor/precompute/z_to_v.py --split dev --workers 8
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import GA, MANIFESTS  # noqa: E402

VRAW, VGEO = f"{GA}/z_vraw", f"{GA}/z_vgeo"


def to_v(c):
    dst = f"{VRAW}/{c['name']}.npz"
    if not os.path.exists(dst):
        z = np.load(f"{GA}/z_raw/{c['name']}.npz")
        T = len(z["f_frame"])
        np.savez_compressed(dst, inv=z["inv_video"], f=z["f_video"], f_frame=z["f_frame"],
                            e=np.zeros((T, 248), np.float16), stride=z["stride"], W=z["W"], H=z["H"], keys=z["keys"])
    from precompute.geo_features import one
    return one((c, dst, f"{VGEO}/{c['name']}.npz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run", default="v2")
    a = ap.parse_args()
    os.makedirs(VRAW, exist_ok=True)
    os.makedirs(VGEO, exist_ok=True)
    seqs = [c for c in json.load(open(f"{MANIFESTS}/z_{a.split}.json")) if os.path.exists(f"{GA}/z_raw/{c['name']}.npz")]
    with Pool(a.workers) as p:
        st = p.map(to_v, seqs, chunksize=1)
    print(f"V geometry: {sum(s[1] == 'ok' for s in st)} ok, {sum(s[1].startswith('FAIL') for s in st)} failed", flush=True)
    from calibrate import load_run
    from geoanchor.fallback import apply
    from geoanchor.features import clip_features
    from precompute.build_store import pad
    from train import predict, select_features
    model, cfg = load_run(a.run)
    calib = json.load(open(f"{GA}/runs/{a.run}/calib.json"))
    S = []
    for c in seqs:
        g = dict(np.load(f"{VGEO}/{c['name']}.npz"))
        f = clip_features(g)
        f.update(name=c["name"], f0=float(g["f0"]))
        S.append(f)
    d = select_features(pad(S, max(s["T"] for s in S)), cfg)
    delta, sigma = predict(model, d, "cpu")
    out = {}
    for s, de, sg in zip(S, delta.tolist(), sigma.tolist()):
        out[s["name"]] = apply(s["f0"], de, sg, s["T"], calib)[0]
    json.dump(out, open(f"{GA}/z_vfocal_{a.split}.json", "w"), indent=1)
    print(f"B3: {len(out)} sequences; adopted {sum(abs(out[s['name']] - s['f0']) > 0 for s in S)}", flush=True)


if __name__ == "__main__":
    main()
