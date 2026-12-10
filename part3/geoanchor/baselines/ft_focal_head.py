"""Control "方案 1" (design doc 8.2, the most important control): fine-tune Depth Pro 2's focal head on the same
training data as GeoAnchor, with no geometry input. Answers "is the geometry input needed, or is fine-tuning enough?".

- Same train / val clips as GeoAnchor (train manifest, same zooms / crop modes / downscaling); val for selection only.
- Trainable: the FoV head (FOVHead, query-token attention over the ViT-S taps); the DINOv3 ViT-S trunk stays frozen
  (fine-tuning the trunk too is left as a variant).
- Loss on the per-frame log focal: smooth-L1 (beta = log 1.05) + relu(err - log 1.03), the L_f + L_over of GeoAnchor.
- Prediction follows Depth Pro 2 exactly: video clip focal = median FoV of the first 16 frames
  (model.infer_video's rule, DEFAULT_WINDOW = 16); NYU = per image.

    env/bin/python code/part3/geoanchor/baselines/ft_focal_head.py cache     # CPU: frames at FoV-input size
    env/bin/python code/part3/geoanchor/baselines/ft_focal_head.py train
    env/bin/python code/part3/geoanchor/baselines/ft_focal_head.py predict --split dev test nyu
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data.splits import assert_no_leak  # noqa: E402
from paths import GA, MANIFESTS  # noqa: E402

OUT = f"{GA}/runs/ft_head"  # overridden by --out_name (stage 1b: ft_head_v2)
CACHE = f"{GA}/ft_cache"
BETA, OVER_M = math.log(1.05), math.log(1.03)
WINDOW = 16


def fov_input_size(h, w, max_short=512):
    short = max(32, min(max_short, min(h, w) // 32 * 32))
    s = short / min(h, w)
    return max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)


def resize_like_fov(img):
    """uint8 RGB -> uint8 at the FoV network's input size, with the same bilinear + antialias resize (normalisation
    is per-channel affine, so resizing before normalising is equivalent up to uint8 rounding)."""
    h, w = img.shape[:2]
    nh, nw = fov_input_size(h, w)
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True)
    return x[0].round().clamp(0, 255).byte().permute(1, 2, 0).numpy()


def cache_clip(c):
    from precompute.dp2_infer import load_frames
    dst = f"{CACHE}/{c['name']}.npz"
    if os.path.exists(dst):
        return
    imgs = load_frames(c)
    H, W = imgs[0].shape[:2]
    small = np.stack([resize_like_fov(im) for im in imgs])
    np.savez(dst[:-4] + ".tmp.npz", x=small, H=H, W=W, f_gt=np.array([fr["K"][0] for fr in c["frames"]]))
    os.replace(dst[:-4] + ".tmp.npz", dst)


def load_model():
    from depth_pro_2 import create_model_and_transforms
    model, _ = create_model_and_transforms("depthpro2-h")
    return model.fov.to("cuda").eval()


def norm(x):
    from depth_pro_2.model import _normalization
    mean, std = _normalization(x.device)
    return (x.float() / 255.0 - mean) / std


def focal_from_fov(fov_deg, H, W):
    """Per-frame focal (px at H x W) from the shorter side's angle, as median_focal_length_px does per frame."""
    a = fov_deg[:, 0] if W < H else fov_deg[:, 1]
    side = W if W < H else H
    return 0.5 * side / torch.tan(torch.deg2rad(a) / 2.0)


def fov_forward(fov, x_small, H, W):
    """x_small: uint8 [T, h, w, 3] already at input size. Returns FoV degrees at the original H x W."""
    from depth_pro_2.network.fov import autocast_for, crop_angles_to_full
    x = norm(torch.from_numpy(x_small).cuda().permute(0, 3, 1, 2))
    y = fov.resize(x)  # identity size here; keeps the 16:9 centre crop of the original code
    with torch.no_grad(), autocast_for(y.device, fov.precision)():
        tokens, grid = fov.encode(y)
    logits = fov.head(tokens.float(), grid)
    deg = fov.min_fov_deg + torch.sigmoid(logits) * (fov.max_fov_deg - fov.min_fov_deg)
    fh, fw = x.shape[-2:]
    ch, cw = y.shape[-2:]
    if (ch, cw) != (fh, fw):
        deg = crop_angles_to_full(deg, (ch * H / fh, cw * W / fw), (H, W))
    return deg


def loss_fn(f_pred, f_gt):
    err = torch.log(f_pred) - torch.log(f_gt)
    return (F.smooth_l1_loss(err, torch.zeros_like(err), beta=BETA, reduction="none") + F.relu(err - OVER_M)).mean()


def load_manifests(names):
    return [c for n in names for c in json.load(open(f"{MANIFESTS}/{n}.json"))]


def cmd_cache(a):
    os.makedirs(CACHE, exist_ok=True)
    clips = [c for c in load_manifests(a.manifests) if c["split"] in ("train", "val")]
    with Pool(a.workers) as p:
        for k, _ in enumerate(p.imap_unordered(cache_clip, clips, chunksize=2)):
            if k % 200 == 0:
                print(f"cache {k}/{len(clips)}", flush=True)
    print("CACHE_DONE", flush=True)


def cmd_train(a):
    man = load_manifests(a.manifests)
    assert_no_leak(man)
    os.makedirs(OUT, exist_ok=True)
    tr = [c["name"] for c in man if c["split"] == "train"]
    va = [c["name"] for c in man if c["split"] == "val"]
    unit = {c["name"]: c["crop_factor"] == 1.0 for c in man}
    class Lazy(dict):  # stage 1b: the cache (15 GB) no longer fits the shared server's free RAM; read per clip
        def __missing__(self, n):
            return dict(np.load(f"{CACHE}/{n}.npz"))
    data = Lazy()
    fov = load_model()
    for p in fov.parameters():
        p.requires_grad_(False)
    for p in fov.head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(fov.head.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    p_unit = np.mean([unit[n] for n in tr])
    w = np.array([0.4 / p_unit if unit[n] else 0.6 / (1 - p_unit) for n in tr])
    best, log = None, []

    def evaluate(names):
        fov.eval()
        tot = []
        with torch.no_grad():
            for n in names:
                d = data[n]
                f = focal_from_fov(fov_forward(fov, d["x"], int(d["H"]), int(d["W"])), int(d["H"]), int(d["W"]))
                tot.append(loss_fn(f, torch.from_numpy(d["f_gt"]).cuda().float()).item())
        return float(np.mean(tot))

    v0 = evaluate(va)
    print(f"val loss before fine-tuning (= Depth Pro 2): {v0:.4f}", flush=True)
    torch.save(fov.head.state_dict(), f"{OUT}/head_best.pt")
    best = v0
    for ep in range(a.epochs):
        fov.train()
        order = rng.choice(len(tr), len(tr), replace=True, p=w / w.sum())
        t0, tot = time.time(), []
        for k in order:
            d = data[tr[k]]
            f = focal_from_fov(fov_forward(fov, d["x"], int(d["H"]), int(d["W"])), int(d["H"]), int(d["W"]))
            loss = loss_fn(f, torch.from_numpy(d["f_gt"]).cuda().float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot.append(loss.item())
        vl = evaluate(va)
        log.append(dict(epoch=ep, train=float(np.mean(tot)), val=vl, sec=time.time() - t0))
        print(f"ep {ep} train {np.mean(tot):.4f} val {vl:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if vl < best:
            best = vl
            torch.save(fov.head.state_dict(), f"{OUT}/head_best.pt")
    json.dump(dict(val_before=v0, log=log, best=best, lr=a.lr, epochs=a.epochs), open(f"{OUT}/train_log.json", "w"), indent=1)


def cmd_predict(a):
    """Exact Depth Pro 2 path (transform at full resolution -> fov.focal_length_px), only the head weights differ.
    The FoV network is very sensitive to imperceptible input changes (uint8 rounding of the resized frame moved one
    test frame from 29.6 to 40.5 deg), so prediction must not use the training cache."""
    from depth_pro_2 import create_model_and_transforms
    from precompute.dp2_infer import load_frames
    model, transform = create_model_and_transforms("depthpro2-h")
    fov = model.fov.to("cuda").eval()
    if not a.original:
        fov.head.load_state_dict(torch.load(f"{OUT}/head_best.pt"))
    for split in a.split:
        out = {}
        if split == "nyu":
            from geo import _legacy  # noqa: F401
            import e7_nyu
            files = e7_nyu.test_files(os.path.expanduser("~/p3_data/nyu/x/val/official"),
                                      os.path.expanduser("~/p3_data/nyu/splits.mat"))
            for zf in e7_nyu.ZOOMS:
                x0, y0, w, h = e7_nyu.window(zf)
                for fpath in files:
                    key = os.path.basename(fpath)[:-3]
                    rgb, _ = e7_nyu.load(fpath)
                    with torch.no_grad():
                        f = fov.focal_length_px(transform(rgb[y0:y0 + h, x0:x0 + w].copy()).cuda()[None])
                    out[f"nyu_z{int(round(zf * 10))}_{key}"] = float(f)
        else:
            for c in json.load(open(f"{MANIFESTS}/{split}.json")):
                imgs = load_frames(c)[:WINDOW]
                with torch.no_grad():
                    f = fov.focal_length_px(torch.stack([transform(im).cuda() for im in imgs]))
                out[c["name"]] = float(f)
        os.makedirs(OUT, exist_ok=True)
        json.dump(out, open(f"{OUT}/focals_{split}{'_original' if a.original else ''}.json", "w"), indent=1)
        print(f"{split}: {len(out)} focals", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train", "predict"])
    ap.add_argument("--split", nargs="*", default=["dev", "test", "nyu"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--manifests", nargs="+", default=["train"])
    ap.add_argument("--out_name", default="ft_head")
    ap.add_argument("--original", action="store_true", help="predict with the released head (path check: must "
                    "reproduce Depth Pro 2's own focal up to uint8 rounding of the resized input)")
    a = ap.parse_args()
    global OUT
    OUT = f"{GA}/runs/{a.out_name}"
    dict(cache=cmd_cache, train=cmd_train, predict=cmd_predict)[a.cmd](a)


if __name__ == "__main__":
    main()
