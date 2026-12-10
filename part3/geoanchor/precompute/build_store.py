"""Feature store: one .pt per split with padded tensors, built from the geo npz files.

train / val: every clip in full plus `--subsets` random frame subsets per clip (sizes 1, 1, 2, 3, T // 2 ...), so the
model also sees single images (T = 1, the NYU / single-image regime) and short clips.
dev: full clips plus every frame alone (single-image calibration, as check 3's single-frame proxy).
test / nyu: full clips only.

    env/bin/python code/part3/geoanchor/precompute/build_store.py --split train val dev test nyu
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geoanchor.features import clip_features  # noqa: E402
from paths import GEO, MANIFESTS, STORE  # noqa: E402

SUBSET_SIZES = (1, 1, 2, 3, 5)


def samples_of(job):
    name, meta, mode, n_sub, seed = job
    g = dict(np.load(f"{GEO}/{name}.npz"))
    T = int(g["T"])
    out = [(None, "full")]
    if mode == "aug":
        rng = np.random.default_rng(seed)
        for k in range(n_sub):
            s = SUBSET_SIZES[k] if k < len(SUBSET_SIZES) else max(1, T // 2)
            if s < T:
                out.append((np.sort(rng.choice(T, s, replace=False)), f"sub{s}"))
    elif mode == "frames" and T > 1:
        out += [(np.array([t]), "frame") for t in range(T)]
        rng = np.random.default_rng(seed)  # stage 1b: short clips (2-3 frames) for their own fallback thresholds
        for s in (2, 2, 3, 3):
            if s < T:
                out.append((np.sort(rng.choice(T, s, replace=False)), "short"))
    res = []
    for idx, kind in out:
        f = clip_features(g, idx)
        f.update(meta, name=name, kind=kind, f0=float(g["f0"]), r0_focal=float(g["r0"]),
                 frames=None if idx is None else idx.tolist())
        res.append(f)
    return res


def pad(samples, tmax):
    B = len(samples)
    df, de = samples[0]["xf"].shape[1], samples[0]["e"].shape[1]
    xf, e = torch.zeros(B, tmax, df), torch.zeros(B, tmax, de, dtype=torch.float16)
    mask = torch.zeros(B, tmax, dtype=torch.bool)
    for i, s in enumerate(samples):
        T = s["T"]
        xf[i, :T], e[i, :T], mask[i, :T] = torch.from_numpy(s["xf"]), torch.from_numpy(s["e"]).half(), True
    return dict(xf=xf, e=e, mask=mask, xc=torch.from_numpy(np.stack([s["xc"] for s in samples])),
                anchors=torch.from_numpy(np.stack([s["anchors"] for s in samples])),
                y=torch.tensor([s["y"] for s in samples]),
                meta=[{k: v for k, v in s.items() if k not in ("xf", "xc", "e", "anchors", "y")} for s in samples])


def clips_for(split, manifests=("train",)):
    if split == "nyu":
        return [(os.path.basename(p)[:-4], dict(dataset="nyu", crop_factor=int(os.path.basename(p).split("_")[1][1:]) / 10,
                                                split="nyu", key=os.path.basename(p)[:-4].split("_", 2)[2]))
                for p in sorted(glob.glob(f"{GEO}/nyu_z*.npz")) if not p.endswith(".tmp.npz")]
    mans = manifests if split in ("train", "val") else (split,)
    out = []
    for c in (c for m in mans for c in json.load(open(f"{MANIFESTS}/{m}.json"))):
        if c.get("split", split) != split or not os.path.exists(f"{GEO}/{c['name']}.npz"):
            continue
        out.append((c["name"], dict(dataset=c["dataset"], crop_factor=float(c.get("crop_factor", 1.0)), split=split,
                                    crop_mode=c.get("crop_mode", "crop"), vid=c.get("vid"))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["train", "val", "dev", "test", "nyu"])
    ap.add_argument("--subsets", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--manifests", nargs="+", default=["train"], help="train / val sources (stage 1b: train sun)")
    ap.add_argument("--suffix", default="", help="store file suffix for train / val / dev (stage 1b: _v2)")
    a = ap.parse_args()
    os.makedirs(STORE, exist_ok=True)
    for split in a.split:
        clips = clips_for(split, a.manifests)
        mode = "aug" if split in ("train", "val") else ("frames" if split == "dev" else "full")
        jobs = [(n, m, mode, a.subsets, k) for k, (n, m) in enumerate(clips)]
        with Pool(a.workers) as p:
            S = [s for r in p.map(samples_of, jobs, chunksize=4) for s in r]
        if not S:
            print(f"{split}: no clips", flush=True)
            continue
        tmax = max(s["T"] for s in S)
        sfx = a.suffix if split in ("train", "val", "dev") else ""
        torch.save(pad(S, tmax), f"{STORE}/{split}{sfx}.pt")
        print(f"{split}: {len(clips)} clips -> {len(S)} samples, T max {tmax}", flush=True)


if __name__ == "__main__":
    main()
