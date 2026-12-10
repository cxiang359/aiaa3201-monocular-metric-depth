"""Frozen Depth Pro 2 pass for Mode Z sequences (server, GPU). Plan section 6; one npz per sequence.

  inv_video [T,h,w]  video-mode inverse depth over the sequence (window 16 >= T: one window), strided ~480 wide
  inv_single         (--single) single-image inverse depth per frame (oracle O2 / baseline B2)
  f_video   [T]      the video mode's shared focal (baseline B0)
  f_frame   [T]      the FoV network's per-frame focal (baseline B1, anchor A1)
  f_ft2     [T]      the frozen fine-tuned FoV head v2 (stage 1b), per frame (anchor A2)
All focal values in px of the processed frame (W x H, identical for every frame of a sequence).

    env/bin/python code/part3/geoanchor/precompute/mode_z_infer.py --manifest <z_dev.json> [--single] [--shard 0/1]
"""
import argparse
import copy
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import GA  # noqa: E402
from precompute.dp2_infer import load_frames  # noqa: E402


def per_frame_focal(fov, xs, H, W):
    from depth_pro_2.network.fov import median_focal_length_px
    out = []
    with torch.no_grad():
        for k in range(0, len(xs), 8):
            deg = fov(torch.stack(xs[k:k + 8]))
            out += [float(median_focal_length_px(deg[i:i + 1], H, W)) for i in range(len(deg))]
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=f"{GA}/z_raw")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--target_w", type=int, default=480)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--ft_head", default=f"{GA}/runs/ft_head_v2/head_best.pt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms("depthpro2-h")
    model = model.to("cuda").eval()
    fov_ft = copy.deepcopy(model.fov)
    fov_ft.head.load_state_dict(torch.load(a.ft_head, map_location="cuda"))
    fov_ft.eval()
    dev = next(model.parameters()).device
    i, n = (int(v) for v in a.shard.split("/"))
    seqs = [c for k, c in enumerate(json.load(open(a.manifest))) if k % n == i]
    for c in seqs:
        dst = f"{a.out}/{c['name']}.npz"
        if os.path.exists(dst):
            continue
        t0 = time.time()
        try:
            imgs = load_frames(c)
        except Exception as ex:  # noqa: BLE001  log and continue; the count is checked by the pipeline
            print(f"FAIL {c['name']}: {type(ex).__name__}: {ex}", flush=True)
            continue
        H, W = imgs[0].shape[:2]
        assert (W, H) == (c["W"], c["H"]), (c["name"], W, H)
        s = max(1, int(round(W / a.target_w)))
        xs = [transform(im).to(dev) for im in imgs]
        with torch.no_grad():
            preds = list(model.infer_video(iter(xs)))
        inv_v, f_v = [], []
        for p in preds:
            inv = p["inverse_depth"].float().cpu().numpy().squeeze()
            if inv.shape != (H, W):
                inv = cv2.resize(inv, (W, H), interpolation=cv2.INTER_LINEAR)
            inv_v.append(inv[::s, ::s].astype(np.float32))
            f_v.append(float(p["focallength_px"]))
        out = dict(inv_video=np.stack(inv_v), f_video=np.array(f_v), f_frame=per_frame_focal(model.fov, xs, H, W),
                   f_ft2=per_frame_focal(fov_ft, xs, H, W), stride=s, W=W, H=H,
                   keys=np.array([f["key"] for f in c["frames"]]))
        if a.single:
            inv_s = []
            with torch.no_grad():
                for x in xs:
                    inv = model.predict_inverse_depth(x[None])[0].float().cpu().numpy().squeeze()
                    if inv.shape != (H, W):
                        inv = cv2.resize(inv, (W, H), interpolation=cv2.INTER_LINEAR)
                    inv_s.append(inv[::s, ::s].astype(np.float32))
            out["inv_single"] = np.stack(inv_s)
        np.savez_compressed(dst[:-4] + ".tmp.npz", **out)
        os.replace(dst[:-4] + ".tmp.npz", dst)
        print(f"{c['name']}: T={len(imgs)} {W}x{H} f_video {f_v[0]:.0f} f_frame {out['f_frame'].round().astype(int).tolist()} "
              f"{(time.time() - t0) / len(imgs):.2f} s/frame", flush=True)
    print("ZINFER_DONE", flush=True)


if __name__ == "__main__":
    main()
