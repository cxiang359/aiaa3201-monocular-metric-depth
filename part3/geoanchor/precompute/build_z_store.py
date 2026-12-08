"""Mode Z feature store: one .pt per split (plan section 6.3). Small tensors only; depth stays in the raw npz.

Inference fields (may enter forward): anchors [N,T,K] (log f/W, NaN invalid), amask, stats [N,T,F], xf [N,T,Df],
edge_index [N,E,2], edge_l [N,E], edge_stats [N,E,G], xe [N,E,De], fmask, emask.
Label fields (loss / evaluation only): gt [N,T] = log(f_gt / W), zooms [N,T].

Learned-model features deliberately exclude absolute field-of-view cues (no log f/W of any anchor, no image size, no
time index): stage 1 showed a single-camera model learns the camera instead of the geometry. Frame features are the
frame statistics plus the anchors RELATIVE to the DP2 anchor; edge features are registration quality, cycle
consistency and the disagreement between the edge and the anchors' own frame-to-frame differences.

    env/bin/python code/part3/geoanchor/precompute/build_z_store.py --split dev test train val
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import GA, MANIFESTS  # noqa: E402

GEO = f"{GA}/z_geo"
OUT = f"{GA}/z_store"


def cycle_residual(T, idx, l):
    """Per edge: mean |l_ij + l_jk - l_ik| over triangles through the edge (0 if none)."""
    L = {}
    for (i, j), v in zip(map(tuple, idx), l):
        L[(i, j)], L[(j, i)] = v, -v
    out = np.zeros(len(l))
    for e, (i, j) in enumerate(map(tuple, idx)):
        r = [abs(L[(i, k)] + L[(k, j)] - L[(i, j)]) for k in range(T) if k not in (i, j) and (i, k) in L and (k, j) in L]
        out[e] = np.mean(r) if r else 0.0
    return out


def one(name, meta):
    g = np.load(f"{GEO}/{name}.npz")
    A, st = g["anchors"], g["stats"]
    T = len(A)
    amask = np.isfinite(A)
    rel = np.where(amask[:, 1:], A[:, 1:] - A[:, :1], 0.0)
    xf = np.concatenate([st, rel, amask[:, 1:].astype(float)], 1)
    idx, es = g["edge_index"], g["edge_stats"]
    l = es[:, 0] if len(es) else np.zeros(0)
    cyc = cycle_residual(T, idx, l) if len(idx) else np.zeros(0)
    if len(idx):
        d_dp2 = (A[idx[:, 1], 0] - A[idx[:, 0], 0]) - l
        s_ok = amask[idx[:, 0], 2] & amask[idx[:, 1], 2]
        d_st = np.where(s_ok, (np.nan_to_num(A[idx[:, 1], 2]) - np.nan_to_num(A[idx[:, 0], 2])) - l, 0.0)
        xe = np.stack([np.abs(l), np.log1p(es[:, 1]), es[:, 2], es[:, 3] * 1e3, np.abs(es[:, 4]), es[:, 5],
                       es[:, 6] * 1e2, cyc * 1e2, np.abs(d_dp2), np.abs(d_st), s_ok.astype(float)], 1)
    else:
        xe = np.zeros((0, 11))
    return dict(T=T, A=A, amask=amask, st=st, xf=xf, idx=idx, l=l, es=es, xe=xe, gt=g["gt_log_phi"],
                zooms=g["zooms"], meta=dict(meta, name=name, T=T, W=int(g["W"]), H=int(g["H"]),
                                            edges=int(len(idx)), edges_tried=int(g["edges_tried"]),
                                            f_video=g["f_video"].tolist(), f_frame=g["f_frame"].tolist(),
                                            f_ft2=g["f_ft2"].tolist()))


def pack(S):
    N, T, E = len(S), max(s["T"] for s in S), max(1, max(len(s["l"]) for s in S))
    K, F, Df, G, De = S[0]["A"].shape[1], S[0]["st"].shape[1], S[0]["xf"].shape[1], 7, 11
    d = dict(anchors=torch.full((N, T, K), float("nan"), dtype=torch.float64), amask=torch.zeros(N, T, K, dtype=torch.bool),
             stats=torch.zeros(N, T, F, dtype=torch.float64), xf=torch.zeros(N, T, Df, dtype=torch.float64),
             fmask=torch.zeros(N, T, dtype=torch.bool), edge_index=torch.zeros(N, E, 2, dtype=torch.long),
             edge_l=torch.zeros(N, E, dtype=torch.float64), edge_stats=torch.zeros(N, E, G, dtype=torch.float64),
             xe=torch.zeros(N, E, De, dtype=torch.float64), emask=torch.zeros(N, E, dtype=torch.bool),
             gt=torch.zeros(N, T, dtype=torch.float64), zooms=torch.ones(N, T, dtype=torch.float64), meta=[])
    for n, s in enumerate(S):
        t, e = s["T"], len(s["l"])
        d["anchors"][n, :t] = torch.from_numpy(s["A"])
        d["amask"][n, :t] = torch.from_numpy(s["amask"])
        d["stats"][n, :t] = torch.from_numpy(s["st"])
        d["xf"][n, :t] = torch.from_numpy(s["xf"])
        d["fmask"][n, :t] = True
        d["gt"][n, :t] = torch.from_numpy(s["gt"])
        d["zooms"][n, :t] = torch.from_numpy(s["zooms"])
        if e:
            d["edge_index"][n, :e] = torch.from_numpy(s["idx"])
            d["edge_l"][n, :e] = torch.from_numpy(s["l"])
            d["edge_stats"][n, :e] = torch.from_numpy(s["es"])
            d["xe"][n, :e] = torch.from_numpy(s["xe"])
            d["emask"][n, :e] = True
        d["meta"].append(s["meta"])
    d["anchors"] = torch.nan_to_num(d["anchors"], nan=0.0)  # masked by amask everywhere
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["dev", "test", "val", "train"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for sp in a.split:
        man = json.load(open(f"{MANIFESTS}/z_{sp}.json"))
        S, miss = [], 0
        for c in man:
            if not os.path.exists(f"{GEO}/{c['name']}.npz"):
                miss += 1
                continue
            S.append(one(c["name"], dict(split=sp, group=c["group"], traj=c["traj"], dataset=c["dataset"],
                                         source=c["source"])))
        if S:
            torch.save(pack(S), f"{OUT}/{sp}.pt")
        print(f"{sp}: {len(S)} sequences packed, {miss} missing", flush=True)


if __name__ == "__main__":
    main()
