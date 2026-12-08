"""E0 step 2 (server, GPU): Depth Pro 2 per-frame inverse depth + focal for every frame in the E0 manifest.

Saves one npz per clip: inv [T, h, w] float32 (strided to ~target_w wide, pixel (i, j) = original (s*i, s*j)),
f [T] (Depth Pro 2's focal in px at the RGB resolution), stride s, W, H, keys. Inverse depth does not depend on
the focal length (depth = f / (W * inv)), so the structural method and every focal setting reuse one pass.

    cd ~/p3_gap && env/bin/python code/part3/structfocal/e0_dp2_infer.py --pack ~/p3_data/e0_pack \
        --data ~/p3_data --out ~/p3_gap/e0_raw
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=os.path.expanduser("~/p3_data/e0_pack"))
    ap.add_argument("--data", default=os.path.expanduser("~/p3_data"), help="root for arkit/<vid>/wide/*.png")
    ap.add_argument("--out", default=os.path.expanduser("~/p3_gap/e0_raw"))
    ap.add_argument("--model", default="depthpro2-h")
    ap.add_argument("--target_w", type=int, default=480)
    ap.add_argument("--manifest", default="manifest.json", help="manifest_e3.json for the E3 crops")
    ap.add_argument("--video", action="store_true", help="Depth Pro 2 video mode (infer_video, default settings); "
                    "saved as <model>-video_<clip>.npz with f = the video mode's single focal for every frame")
    ap.add_argument("--datasets", nargs="*", help="only these datasets from the manifest")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms(a.model)
    model = model.to("cuda").eval()
    dev = next(model.parameters()).device
    man = json.load(open(f"{a.pack}/{a.manifest}"))
    tag = a.model + ("-video" if a.video else "")
    for clip in man:
        if a.datasets and clip["dataset"] not in a.datasets:
            continue
        dst = f"{a.out}/{tag}_{clip['name']}.npz"
        if os.path.exists(dst):
            continue
        invs, fs, keys = [], [], []
        t0 = time.time()
        if a.video:
            root = a.data if clip["dataset"] == "arkit" else a.pack
            imgs = []
            for fr in clip["frames"]:
                im = cv2.imread(os.path.join(root, fr["rgb"]), cv2.IMREAD_COLOR)[..., ::-1]
                if "crop" in fr:
                    x0, y0, cw, ch = fr["crop"]
                    im = im[y0:y0 + ch, x0:x0 + cw]
                imgs.append(im)
            H, W = min(i.shape[0] for i in imgs), min(i.shape[1] for i in imgs)  # ETH3D terrace: mixed sizes
            imgs = [i[:H, :W].copy() for i in imgs]
            s = max(1, int(round(W / a.target_w)))
            with torch.no_grad():
                preds = list(model.infer_video(transform(im).to(dev) for im in imgs))
            for fr, p in zip(clip["frames"], preds):
                inv = p["inverse_depth"].float().cpu().numpy().squeeze()
                if inv.shape != (H, W):
                    inv = cv2.resize(inv, (W, H), interpolation=cv2.INTER_LINEAR)
                invs.append(inv[::s, ::s].astype(np.float32))
                fs.append(float(p["focallength_px"]))
                keys.append(fr["key"])
        for fr in ([] if a.video else clip["frames"]):
            root = a.data if clip["dataset"] == "arkit" else a.pack
            img = cv2.imread(os.path.join(root, fr["rgb"]), cv2.IMREAD_COLOR)[..., ::-1]  # RGB uint8
            if "crop" in fr:  # E3: centre crop, no resize
                x0, y0, cw, ch = fr["crop"]
                img = img[y0:y0 + ch, x0:x0 + cw]
            img = img.copy()
            H, W = img.shape[:2]
            with torch.no_grad():
                x = transform(img).to(dev)
                inv = model.predict_inverse_depth(x[None])[0].float().cpu().numpy().squeeze()
                f = float(model.fov.focal_length_px(x[None]))
            if inv.shape != (H, W):
                print("resizing inverse depth", inv.shape, "->", (H, W), flush=True)
                inv = cv2.resize(inv, (W, H), interpolation=cv2.INTER_LINEAR)
            s = max(1, int(round(W / a.target_w)))
            invs.append(inv[::s, ::s].astype(np.float32))
            fs.append(f)
            keys.append(fr["key"])
        # ETH3D terrace mixes 4 cameras whose sizes differ by a few pixels: crop to the common top-left size
        h, w = min(x.shape[0] for x in invs), min(x.shape[1] for x in invs)
        np.savez_compressed(dst, inv=np.stack([x[:h, :w] for x in invs]), f=np.array(fs), stride=s, W=W, H=H, keys=np.array(keys))
        print(f"{clip['name']}: {len(fs)} frames, f median {np.median(fs):.1f}, "
              f"{(time.time() - t0) / len(fs):.2f} s/frame", flush=True)


if __name__ == "__main__":
    main()
