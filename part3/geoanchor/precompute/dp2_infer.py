"""Frozen Depth Pro 2 pass for GeoAnchor (server, GPU). Extends structfocal/e0_dp2_infer.py --video
(archived in tag archive/GeoAnchor).

Per clip of a manifest (train manifest or the e0_pack dev / test manifests):
  inv      video-mode inverse depth, strided to ~target_w wide (identical to e0_dp2_infer --video);
  f        the video mode's clip focal for every frame (what the E2 evaluation calls DP2 / f0);
  f_frame  each frame's own focal from the FoV network (single-frame estimate);
  e        the FoV head's normalised query token per frame (248-d, float16) = focal-head feature e_t.
--reuse DIR...: take inv / f from a frozen e0_dp2_infer --video cache when one exists (dev / test sets).
NYU (--nyu): single-image mode as E7; inverse depth and focal are taken from the E7 cache (~/p3_gap/e7_raw) and only
the FoV network is re-run for e (its focal is checked against the cache), one npz per image and zoom.

    env/bin/python code/part3/geoanchor/precompute/dp2_infer.py --manifest ~/p3_gap/geoanchor/manifests/train.json \
        --out ~/p3_gap/geoanchor/dp2_raw [--shard 0/2]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from data.zoom import apply  # noqa: E402
from paths import DATA, PACK, RAW  # noqa: E402


def rgb_root(c):
    return DATA if c["dataset"] in ("arkit", "arkit_train") else PACK


def load_frames(c):
    root = rgb_root(c)
    imgs = []
    for fr in c["frames"]:
        im = cv2.imread(os.path.join(root, fr["rgb"]), cv2.IMREAD_COLOR)[..., ::-1]
        imgs.append(apply(im, fr))
    H, W = min(i.shape[0] for i in imgs), min(i.shape[1] for i in imgs)  # ETH3D terrace: mixed sizes
    return [np.ascontiguousarray(i[:H, :W]) for i in imgs]


class FovTap:
    """Per-frame FoV focal and the head's final normalised query token."""

    def __init__(self, model):
        self.model, self.buf = model, []
        model.fov.head.norm.register_forward_hook(lambda m, i, o: self.buf.append(o[:, 0] if o.dim() == 3 else o))

    @torch.no_grad()
    def __call__(self, xs, H, W, chunk=8):
        from depth_pro_2.network.fov import median_focal_length_px
        fr, es = [], []
        for k in range(0, len(xs), chunk):
            x = torch.stack(xs[k:k + chunk])
            self.buf.clear()
            fov = self.model.fov(x)
            es.append(self.buf[-1].float().cpu())
            fr += [float(median_focal_length_px(fov[i:i + 1], H, W)) for i in range(len(x))]
        self.buf.clear()
        return np.array(fr), torch.cat(es).numpy().astype(np.float16)


def run_manifest(a, model, transform, tap, dev):
    clips = json.load(open(a.manifest))
    i, n = (int(v) for v in a.shard.split("/"))
    clips = [c for k, c in enumerate(clips) if k % n == i]
    if a.split:
        clips = [c for c in clips if c.get("split") in a.split]
    for c in clips:
        dst = f"{a.out}/{c['name']}.npz"
        if os.path.exists(dst):
            continue
        t0 = time.time()
        imgs = load_frames(c)
        old = [p for p in (f"{d}/depthpro2-h-video_{c['name']}.npz" for d in a.reuse) if os.path.exists(p)]
        try:
            old and np.load(old[0])["inv"]
        except Exception as ex:  # noqa: BLE001  (e0_raw_test/..._arkitc15_47895350.npz is truncated since 12-05)
            print(f"{c['name']}: unreadable cache {old[0]} ({type(ex).__name__}); running inference", flush=True)
            old = []
        if old:  # frozen E2 / E3v cache: identical inverse depth (verified bit-for-bit); only add f_frame and e
            z = np.load(old[0])
            H, W = int(z["H"]), int(z["W"])
            f_frame, e = tap([transform(im[:H, :W].copy()).to(dev) for im in imgs], H, W)
            np.savez_compressed(dst[:-4] + ".tmp.npz", inv=z["inv"], f=z["f"], f_frame=f_frame, e=e, stride=z["stride"], W=W, H=H,
                                keys=z["keys"], reused=old[0])
            os.replace(dst[:-4] + ".tmp.npz", dst)
            print(f"{c['name']}: reused {old[0]}, f {z['f'][0]:.1f} f_frame med {np.median(f_frame):.1f}", flush=True)
            continue
        H, W = imgs[0].shape[:2]
        s = max(1, int(round(W / a.target_w)))
        xs = [transform(im).to(dev) for im in imgs]
        with torch.no_grad():
            preds = list(model.infer_video(iter(xs)))
        invs, fs = [], []
        for p in preds:
            inv = p["inverse_depth"].float().cpu().numpy().squeeze()
            if inv.shape != (H, W):
                inv = cv2.resize(inv, (W, H), interpolation=cv2.INTER_LINEAR)
            invs.append(inv[::s, ::s].astype(np.float32))
            fs.append(float(p["focallength_px"]))
        f_frame, e = tap(xs, H, W)
        np.savez_compressed(dst[:-4] + ".tmp.npz", inv=np.stack(invs), f=np.array(fs), f_frame=f_frame, e=e, stride=s, W=W, H=H,
                            keys=np.array([fr["key"] for fr in c["frames"]]))
        os.replace(dst[:-4] + ".tmp.npz", dst)
        print(f"{c['name']}: {len(fs)} fr {W}x{H} f {fs[0]:.1f} f_frame med {np.median(f_frame):.1f} "
              f"{(time.time() - t0) / len(fs):.2f} s/frame", flush=True)


def run_nyu(a, model, transform, tap, dev):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "research", "structfocal"))
    import e7_nyu
    files = {os.path.basename(f)[:-3]: f for f in e7_nyu.test_files(a.h5, a.splits)}
    for zf in e7_nyu.ZOOMS:
        z = np.load(f"{a.nyu_cache}/depthpro2-h_z{int(round(zf * 10))}.npz")
        inv_all, f_all, keys = z["inv"], z["f"], z["keys"]
        x0, y0, w, h = (int(v) for v in z["window"])
        worst = 0.0
        for k, key in enumerate(keys):
            name = f"nyu_z{int(round(zf * 10))}_{key}"
            dst = f"{a.out}/{name}.npz"
            if os.path.exists(dst):
                continue
            rgb, _ = e7_nyu.load(files[str(key)])
            img = rgb[y0:y0 + h, x0:x0 + w].copy()
            f_frame, e = tap([transform(img).to(dev)], h, w)
            worst = max(worst, abs(f_frame[0] / f_all[k] - 1))
            np.savez_compressed(dst[:-4] + ".tmp.npz", inv=inv_all[k][None].astype(np.float32), f=np.array([f_all[k]]), f_frame=f_frame,
                                e=e, stride=1, W=w, H=h, keys=np.array([str(key)]), window=np.array([x0, y0, w, h]))
            os.replace(dst[:-4] + ".tmp.npz", dst)
        print(f"NYU {zf}x: {len(keys)} images, max |f_frame / f_cache - 1| = {worst:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--out", default=RAW)
    ap.add_argument("--model", default="depthpro2-h")
    ap.add_argument("--target_w", type=int, default=480)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--split", nargs="*")
    ap.add_argument("--nyu", action="store_true")
    ap.add_argument("--reuse", nargs="*", default=[], help="dirs of frozen depthpro2-h-video_<clip>.npz caches")
    ap.add_argument("--nyu_cache", default=os.path.expanduser("~/p3_gap/e7_raw"))
    ap.add_argument("--h5", default=os.path.expanduser("~/p3_data/nyu/x/val/official"))
    ap.add_argument("--splits", default=os.path.expanduser("~/p3_data/nyu/splits.mat"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms(a.model)
    model = model.to("cuda").eval()
    dev = next(model.parameters()).device
    tap = FovTap(model)
    (run_nyu if a.nyu else run_manifest)(a, model, transform, tap, dev)
    print("INFER_DONE", flush=True)


if __name__ == "__main__":
    main()
