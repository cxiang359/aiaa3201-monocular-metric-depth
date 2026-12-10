"""Mode Z sequences (MODE_Z_TRAINING_PLAN.md sections 5, 10.2; PREREG_stage2.md section 2).

Every sequence: T frames of one fixed size (W, H) = the source frame after an optional downscale (`base`); frame t is
a centre crop of zoom z_t resized back to (W, H). Per-frame GT intrinsics are exact (integer crop box, data.zoom).
Normalised focal phi_t = f_t / W; all frames share W, so log-ratios of phi equal log-ratios of f.

Sources and roles (split by the underlying scene BEFORE generating augmentations; all augmentations of one source
image stay in one split):
  train / val  ARKitScenes Training fold (val = visit-id hash, same rule as stage 1) + SUN RGB-D non-NYU
               (val = md5(rel) % 1000 < 100). Pure zoom from single images (S2).
  dev          ARKitScenes dev scenes (~/p3_data/arkit, 17) and SUN RGB-D images never used by any manifest
               (md5 % 1000 in [100, 160) and not in sun.json): pure zoom (PZ-A style, + identity controls);
               Bonn dev sequences (balloon2 / crowd2 / person_tracking2, already used): real motion + zoom (PZ-B style).
  test         ARKitScenes Validation videos never used before (scratch/arkit_val_new, 120 scenes): PZ-A;
               new Bonn sequences (scratch/bonn_new): PZ-B.  Generated once; never read by training / calibration.

Trajectories (train): identity 10 %; of the rest linear-in 30, smooth-in 20, zoom-out 20, in-out cycle 20, step 10;
T in {5, 7, 9}; z_lo log-uniform [1, 1.5], z_hi log-uniform [max(1.5, 1.2 z_lo), 3]. Evaluation (dev / test):
T = 9, z between 1 and 2, the four groups in (1->2), out (2->1), cycle (1->2->1), step (1->2) in equal shares, plus
identity controls (constant 1.5x) on dev. Interpolation (area / bilinear / bicubic) per sequence; mild JPEG /
sharpen / blur / exposure per frame, independent of z.

    python part3/geoanchor/data/make_zoom_manifest.py --size main
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data.make_manifest import scene_frames  # noqa: E402
from data.splits import folds  # noqa: E402
from data.sunrgbd import samples as sun_samples  # noqa: E402
from data.zoom import center_crop_box, scale_K, transform_K  # noqa: E402
from paths import DATA, MANIFESTS  # noqa: E402

SCR = "/data/disk1/scratch/jzhao469"
SUN_ROOT = f"{SCR}/sunrgbd/SUNRGBD"
VAL_NEW = f"{SCR}/arkit_val_new"
BONN_NEW = f"{SCR}/bonn_new"
BONN_DEV = f"{DATA}/bonn"
BONN_K = [542.822841, 542.576870, 315.593520, 237.756098]
TRAIN_MIX = (("linear_in", 0.30), ("smooth_in", 0.20), ("zoom_out", 0.20), ("cycle", 0.20), ("step", 0.10))
EVAL_TYPES = ("linear_in", "zoom_out", "cycle", "step")
SIZES = dict(debug=(30, 20, 1), pilot=(180, 120, 2), main=(500, 300, 2))  # ARKit images, SUN images, seqs / image


def h1000(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 1000


def zoom_path(kind, T, z_lo, z_hi):
    tau = np.linspace(0, 1, T)
    a, b = math.log(z_lo), math.log(z_hi)
    if kind == "identity":
        g = np.zeros(T)
    elif kind == "linear_in":
        g = tau
    elif kind == "smooth_in":
        g = tau * tau * (3 - 2 * tau)
    elif kind == "zoom_out":
        g = 1 - tau
    elif kind == "cycle":
        g = 1 - np.abs(2 * tau - 1)
    elif kind == "step":
        g = (tau >= 0.5).astype(float)
    else:
        raise ValueError(kind)
    return np.exp(a + g * (b - a))


def frame_aug(rng):
    post = {}
    if rng.random() < 0.3:
        post["jpeg_q"] = int(rng.integers(80, 96))
    if rng.random() < 0.2:
        post["sharpen"] = float(rng.uniform(0.2, 0.5))
    if rng.random() < 0.2:
        post["blur"] = float(rng.uniform(0.3, 0.8))
    if rng.random() < 0.3:
        post["gain"] = float(rng.uniform(0.85, 1.15))
    return post


def make_seq(name, src_frames, W, H, kind, zs, interp, rng, meta, aug=True):
    """src_frames: list (len T) of dicts with rgb / K (at base size) / optional base, depth, key."""
    fr = []
    for t, (s, z) in enumerate(zip(src_frames, zs)):
        box = center_crop_box(W, H, float(z))
        g = dict(key=f"{s['key']}_t{t}", src_key=s["key"], rgb=s["rgb"], full=[W, H], K_orig=s["K"], zoom=float(z),
                 crop=box, resize=interp, post=frame_aug(rng) if aug else {}, K=transform_K(s["K"], box, interp, (W, H)))
        for k in ("base", "depth", "depth_scale"):
            if k in s:
                g[k] = s[k]
        fr.append(g)
    return dict(name=name, frames=fr, traj=kind, zooms=[float(z) for z in zs], W=W, H=H, mode="Z", **meta)


def arkit_source(root, vid, key_frames, base_w=960):
    out = []
    for f in key_frames:
        with Image.open(f["rgb"] if os.path.isabs(f["rgb"]) else f"{root}/{f['rgb']}") as im:  # header only
            W0, H0 = im.size
        W, H = base_w, int(round(H0 * base_w / W0))
        rgb = f["rgb"] if os.path.isabs(f["rgb"]) else f"{root}/{f['rgb']}"
        dep = rgb.replace("/wide/", "/highres_depth/")
        out.append(dict(key=f["key"], rgb=rgb, K=scale_K(f["K"], W / W0, H / H0), base=[W, H],
                        depth=dep if os.path.exists(dep) else None, depth_scale=1000.0))
    return out, W, H


def pure_zoom(sources, rng, n_per, train, prefix, split, extra_meta):
    """sources: list of (source_id, frame_list_at_base, W, H); one image per sequence (static camera)."""
    seqs = []
    for sid, frames, W, H in sources:
        for k in range(n_per):
            f = frames[int(rng.integers(len(frames)))] if train else frames[k % len(frames)]
            if train:
                T = int(rng.choice([5, 7, 9]))
                if rng.random() < 0.10:
                    kind, z_lo = "identity", float(np.exp(rng.uniform(0, math.log(3))))
                    z_hi = z_lo
                else:
                    kind = str(rng.choice([m for m, _ in TRAIN_MIX], p=[p for _, p in TRAIN_MIX]))
                    z_lo = float(np.exp(rng.uniform(0, math.log(1.5))))
                    z_hi = float(np.exp(rng.uniform(math.log(max(1.5, 1.2 * z_lo)), math.log(3.0))))
            else:
                T, kind, z_lo, z_hi = 9, EVAL_TYPES[(len(seqs)) % 4], 1.0, 2.0
            interp = str(rng.choice(["area", "bilinear", "bicubic"]))
            zs = zoom_path(kind, T, z_lo, z_hi)
            seqs.append(make_seq(f"{prefix}_{sid}_{k}", [f] * T, W, H, kind, zs, interp, rng,
                                 dict(split=split, group="PZ-A", source=sid, **extra_meta)))
    return seqs


def identity_controls(sources, rng, prefix, split, extra_meta):
    seqs = []
    for sid, frames, W, H in sources:
        zs = np.full(9, 1.5)
        seqs.append(make_seq(f"{prefix}_{sid}_id", [frames[0]] * 9, W, H, "identity", zs, "area", rng,
                             dict(split=split, group="PZ-D", source=sid, **extra_meta)))
    return seqs


def bonn_windows(seq_dir, name, n_win, rng, split, T=9, step=3):
    """Real camera / object motion + dynamic crop (PZ-B). RGB paired with the nearest depth timestamp."""
    # only frames present on disk (the local copies of the used dev sequences hold the first 190 frames)
    rgb = [l.split() for l in open(f"{seq_dir}/rgb.txt") if not l.startswith("#")]
    rgb = [r for r in rgb if os.path.exists(f"{seq_dir}/{r[1]}")]
    dep = [l.split() for l in open(f"{seq_dir}/depth.txt") if not l.startswith("#")]
    dep = [d for d in dep if os.path.exists(f"{seq_dir}/{d[1]}")]
    dt = np.array([float(d[0]) for d in dep])
    span = (T - 1) * step
    starts = np.linspace(0, len(rgb) - span - 1, n_win).round().astype(int)
    seqs = []
    for w, s0 in enumerate(starts):
        frames = []
        for t in range(T):
            ts, p = rgb[s0 + t * step]
            j = int(np.abs(dt - float(ts)).argmin())
            frames.append(dict(key=ts, rgb=f"{seq_dir}/{p}", K=list(BONN_K), depth=f"{seq_dir}/{dep[j][1]}",
                               depth_scale=5000.0, dt=float(abs(dt[j] - float(ts)))))
        kind = EVAL_TYPES[w % 4]
        zs = zoom_path(kind, T, 1.0, 2.0)
        seqs.append(make_seq(f"bonnz_{name}_{w}", frames, 640, 480, kind, zs, "area", rng,
                             dict(split=split, group="PZ-B", source=f"bonn_{name}", dataset="bonn")))
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="main", choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n_ark, n_sun, n_per = SIZES[a.size]
    fd = folds()
    out = dict(train=[], val=[], dev=[], test=[])

    # train / val: ARKitScenes Training fold scenes
    vids = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{DATA}/arkit_train/*/.done"))
    rng.shuffle(vids)
    for vid in vids[:n_ark]:
        fr = scene_frames(DATA, vid)
        if not fr:
            continue
        split = "val" if h1000(fd[vid][0]) < 100 else "train"
        src, W, H = arkit_source(DATA, vid, fr)
        out[split] += pure_zoom([(vid, src, W, H)], rng, n_per, True, "zarkit", split,
                                dict(dataset="arkit_train", vid=vid))
    # SUN RGB-D: train / val / dev pools
    used_sun = set()
    if os.path.exists(f"{MANIFESTS}/sun.json"):
        used_sun = {f["rgb"] for c in json.load(open(f"{MANIFESTS}/sun.json")) for f in c["frames"]}
    S = sorted(sun_samples(SUN_ROOT), key=lambda s: s["rel"])  # os.walk order is not deterministic
    rng.shuffle(S)
    n_tr_sun, dev_sun = 0, []
    for s in S:
        h = h1000(s["rel"])
        try:
            with Image.open(s["rgb"]) as im:  # header only (the shared disk is slow)
                W0, H0 = im.size
        except OSError:
            continue
        sc = min(1.0, 960 / W0)
        W, H = int(round(W0 * sc)), int(round(H0 * sc))
        f = dict(key=s["rel"].replace("/", "__"), rgb=s["rgb"], K=scale_K(s["K"], W / W0, H / H0) if sc < 1 else s["K"])
        if sc < 1:
            f["base"] = [W, H]
        meta = dict(dataset="sunrgbd", sub=s["sub"])
        if 100 <= h < 160 and s["rgb"] not in used_sun:
            if len(dev_sun) < 40:
                dev_sun.append((s["rel"].replace("/", "__"), [f], W, H))
            continue
        if n_tr_sun >= n_sun or 100 <= h < 160:
            continue
        split = "val" if h < 100 else "train"
        out[split] += pure_zoom([(s["rel"].replace("/", "__"), [f], W, H)], rng, n_per, True, "zsun", split, meta)
        n_tr_sun += 1

    # dev
    erng = np.random.default_rng(1000 + a.seed)
    dev_ark = []  # K of the dev scenes lives in the E0 pack manifest (their folders have no wide_intrinsics)
    for c in json.load(open(f"{DATA}/e0_pack/manifest.json")):
        if c["dataset"] != "arkit":
            continue
        fr = c["frames"]
        pick = [dict(key=f["key"], rgb=f"{DATA}/{f['rgb']}", K=f["K"])
                for f in (fr[i] for i in np.linspace(0, len(fr) - 1, 2).round().astype(int))]
        src, W, H = arkit_source(DATA, c["name"][6:], pick)
        dev_ark.append((c["name"][6:], src, W, H))
    out["dev"] += pure_zoom(dev_ark, erng, 2, False, "zdark", "dev", dict(dataset="arkit"))
    out["dev"] += pure_zoom(dev_sun, erng, 1, False, "zdsun", "dev", dict(dataset="sunrgbd"))
    out["dev"] += identity_controls(dev_ark[:10], erng, "zdark", "dev", dict(dataset="arkit"))
    for q in ("balloon2", "crowd2", "person_tracking2"):
        out["dev"] += bonn_windows(f"{BONN_DEV}/rgbd_bonn_{q}", q, 10, erng, "dev")

    # test (generated once; frozen before any result, PREREG_stage2.md)
    trng = np.random.default_rng(2000 + a.seed)
    test_ark = []
    for vid in sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{VAL_NEW}/*/.done")):
        d = f"{VAL_NEW}/{vid}"
        fr = [dict(key=os.path.basename(p)[:-4], rgb=p) for p in sorted(glob.glob(f"{d}/wide/*.png"))]
        intr = {os.path.basename(p)[:-7]: p for p in glob.glob(f"{d}/wide_intrinsics/*.pincam")}
        if len(fr) < 2 or not intr:
            continue
        keys = sorted(intr, key=lambda k: float(k.split("_")[1]))
        kt = np.array([float(k.split("_")[1]) for k in keys])
        pick = [fr[i] for i in np.linspace(0, len(fr) - 1, 2).round().astype(int)]
        for f in pick:
            kk = f["key"] if f["key"] in intr else keys[int(np.abs(kt - float(f["key"].split("_")[1])).argmin())]
            f["K"] = list(np.loadtxt(intr[kk])[2:])
        src, W, H = arkit_source(VAL_NEW, vid, pick)
        test_ark.append((vid, src, W, H))
    out["test"] += pure_zoom(test_ark, trng, 2, False, "ztark", "test", dict(dataset="arkit"))
    out["test"] += identity_controls(test_ark[:20], trng, "ztark", "test", dict(dataset="arkit"))
    for d in sorted(glob.glob(f"{BONN_NEW}/rgbd_bonn_*")):
        if os.path.exists(f"{d}/rgb.txt") and os.path.exists(f"{d}/depth.txt"):
            out["test"] += bonn_windows(d, os.path.basename(d)[10:], 10, trng, "test")

    # leak audit: underlying scenes / source images are disjoint across roles
    srcs = {k: {c["source"] for c in v} for k, v in out.items()}
    for x in srcs:
        for y in srcs:
            assert x == y or not (srcs[x] & srcs[y]), (x, y, list(srcs[x] & srcs[y])[:3])
    for c in out["train"] + out["val"]:
        assert "NYUdata" not in c["frames"][0]["rgb"]
        if c["dataset"] == "arkit_train":
            assert fd[c["vid"]][1] == "Training"
    # every referenced file must exist (an unreadable Bonn frame stopped the 2026-12-09 night run)
    missing = [(c["name"], f[k]) for v in out.values() for c in v for f in c["frames"] for k in ("rgb", "depth")
               if f.get(k) and not os.path.exists(f[k] if os.path.isabs(f[k]) else f"{DATA}/{f[k]}")]
    assert not missing, f"{len(missing)} missing files, e.g. {missing[:3]}"
    os.makedirs(MANIFESTS, exist_ok=True)
    tag = "" if a.size == "main" else f"_{a.size}"
    for k, v in out.items():
        if k in ("dev", "test") and tag:
            continue
        json.dump(v, open(f"{MANIFESTS}/z_{k}{tag}.json", "w"))
    for k, v in out.items():
        g = {}
        for c in v:
            g[c["group"] + "/" + c["traj"]] = g.get(c["group"] + "/" + c["traj"], 0) + 1
        print(f"{k}: {len(v)} sequences, {sum(len(c['frames']) for c in v)} frames, "
              f"{len(srcs[k])} sources; {dict(sorted(g.items()))}")


if __name__ == "__main__":
    main()
