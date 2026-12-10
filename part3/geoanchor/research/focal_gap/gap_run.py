"""Measure the focal-length gap of metric depth models on video clips with GT depth + GT intrinsics.

For each model and clip, the same frames are evaluated with different focal lengths (part3/focal-gap.md):
  pred      every frame uses the focal length the model predicts for it   ("closed book", per frame)
  median    one focal length for the clip: median of the per-frame predictions (MegaSaM-style init)
  gt        the GT focal length                                            ("open book", upper bound)
Depth Pro 2 additionally runs its own video mode (frames attend to each other; by default one focal
length = median over the first 16-frame window), evaluated with its own focal, the all-frame median, and GT.

Metrics: metric depth, no scale alignment (gap_metrics.py). Nothing from the GT is used except in
the `gt` settings and in scoring.

    python part3/focal_gap/gap_run.py --model dp2-l --clips bonn:balloon2 bonn:crowd2 \
        --data ~/p3_data --out results/figures/part3/focal_gap --raw ~/p3_gap/raw
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gap_data  # noqa: E402
from gap_metrics import clip_metrics  # noqa: E402


# ----------------------------------------------------------------------------- models
class DepthPro2:
    """depth = f_px / (W * inverse_depth); inverse_depth does not depend on f, so one pass per frame."""

    def __init__(self, preset):
        from depth_pro_2 import create_model_and_transforms
        self.model, self.transform = create_model_and_transforms(preset)
        self.video = True

    @torch.no_grad()
    def per_frame(self, frames):
        invs, fs = [], []
        for fr in frames:
            x = self.transform(fr).to(next(self.model.parameters()).device)
            invs.append(self.model.predict_inverse_depth(x[None])[0].float().cpu().numpy())
            fs.append(float(self.model.fov.focal_length_px(x[None])))
        return np.stack(invs), np.array(fs)

    @torch.no_grad()
    def video_mode(self, frames):
        dev = next(self.model.parameters()).device
        preds = list(self.model.infer_video(self.transform(f).to(dev) for f in frames))
        inv = np.stack([p["inverse_depth"].float().cpu().numpy() for p in preds])
        return inv, float(preds[0]["focallength_px"])

    @staticmethod
    def depth(inv, f, W):
        f = np.broadcast_to(np.asarray(f, np.float32).reshape(-1, 1, 1), (len(inv), 1, 1))
        return f / (W * np.maximum(inv, 1e-8))

    def run(self, clip):
        W = clip["frames"].shape[2]
        fx_gt = clip["K"][0, 0]
        t0 = time.time()
        inv, f_pred = self.per_frame(clip["frames"])
        t_img = time.time() - t0
        f_med = float(np.median(f_pred))
        n = len(inv)
        out = {
            "pred": (self.depth(inv, f_pred, W), f_pred),
            "median": (self.depth(inv, f_med, W), np.full(n, f_med)),
            "gt": (self.depth(inv, fx_gt, W), np.full(n, fx_gt)),
        }
        t0 = time.time()
        vinv, f_vid = self.video_mode(clip["frames"])
        t_vid = time.time() - t0
        out["video"] = (self.depth(vinv, f_vid, W), np.full(n, f_vid))
        out["video_median_all"] = (self.depth(vinv, f_med, W), np.full(n, f_med))
        out["video_gt"] = (self.depth(vinv, fx_gt, W), np.full(n, fx_gt))
        return out, {"sec_per_frame_image": t_img / n, "sec_per_frame_video": t_vid / n}


class UniDepthV2:
    def __init__(self, repo):
        from unidepth.models import UniDepthV2 as M
        self.model = M.from_pretrained(repo).to("cuda").eval()

    @torch.no_grad()
    def infer(self, fr, K=None):
        rgb = torch.from_numpy(fr).permute(2, 0, 1)
        cam = None if K is None else torch.as_tensor(K, dtype=torch.float32)  # 3x3 -> Pinhole inside infer
        p = self.model.infer(rgb, cam)
        return p["depth"][0, 0].float().cpu().numpy(), p["intrinsics"][0].float().cpu().numpy()

    def run(self, clip):
        fr = clip["frames"]
        t0 = time.time()
        res = [self.infer(f) for f in fr]
        t = time.time() - t0
        d_pred = np.stack([r[0] for r in res])
        Ks = np.stack([r[1] for r in res])
        f_pred = Ks[:, 0, 0]
        K_med = np.eye(3)
        K_med[0, 0], K_med[1, 1] = np.median(Ks[:, 0, 0]), np.median(Ks[:, 1, 1])
        K_med[0, 2], K_med[1, 2] = np.median(Ks[:, 0, 2]), np.median(Ks[:, 1, 2])
        d_med = np.stack([self.infer(f, K_med)[0] for f in fr])
        d_gt = np.stack([self.infer(f, clip["K"])[0] for f in fr])
        n = len(fr)
        out = {
            "pred": (d_pred, f_pred),
            "median": (d_med, np.full(n, K_med[0, 0])),
            "gt": (d_gt, np.full(n, clip["K"][0, 0])),
            # what if depth simply scaled with focal length? (diagnostic only)
            "median_rescale_only": (d_pred * (K_med[0, 0] / f_pred)[:, None, None], np.full(n, K_med[0, 0])),
        }
        return out, {"sec_per_frame_image": t / n}


class MoGe2:
    def __init__(self, repo):
        from moge.model.v2 import MoGeModel
        self.model = MoGeModel.from_pretrained(repo).to("cuda").eval()

    @torch.no_grad()
    def infer(self, fr, fx=None):
        W = fr.shape[1]
        img = torch.from_numpy(fr).permute(2, 0, 1).float().div(255).to("cuda")
        fov_x = None if fx is None else math.degrees(2 * math.atan(W / (2 * fx)))
        p = self.model.infer(img, fov_x=fov_x)
        d = p["depth"].float().cpu().numpy()
        d[~np.isfinite(d)] = 0
        return d, float(p["intrinsics"][0, 0]) * W  # MoGe intrinsics are normalized by image size

    def run(self, clip):
        fr = clip["frames"]
        t0 = time.time()
        res = [self.infer(f) for f in fr]
        t = time.time() - t0
        d_pred, f_pred = np.stack([r[0] for r in res]), np.array([r[1] for r in res])
        f_med = float(np.median(f_pred))
        fx_gt = clip["K"][0, 0]
        n = len(fr)
        out = {
            "pred": (d_pred, f_pred),
            "median": (np.stack([self.infer(f, f_med)[0] for f in fr]), np.full(n, f_med)),
            "gt": (np.stack([self.infer(f, fx_gt)[0] for f in fr]), np.full(n, fx_gt)),
            "median_rescale_only": (d_pred * (f_med / f_pred)[:, None, None], np.full(n, f_med)),
        }
        return out, {"sec_per_frame_image": t / n}


MODELS = {
    "dp2-s": lambda: DepthPro2("depthpro2-s"),
    "dp2-l": lambda: DepthPro2("depthpro2-l"),
    "dp2-h": lambda: DepthPro2("depthpro2-h"),
    "unidepthv2-l": lambda: UniDepthV2("lpiccinelli/unidepth-v2-vitl14"),
    "unidepthv2-s": lambda: UniDepthV2("lpiccinelli/unidepth-v2-vits14"),
    "moge2-l": lambda: MoGe2("Ruicheng/moge-2-vitl-normal"),
}


def load_clip(spec, root, n=110):
    kind, seq = spec.split(":")
    if kind == "bonn":
        return gap_data.bonn(os.path.join(root, "bonn"), seq, n=n)
    if kind == "tum":
        return gap_data.tum_fr1(os.path.join(root, "tum"), seq, n=n)
    raise ValueError(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/p3_data"))
    ap.add_argument("--out", default="results/figures/part3/focal_gap")
    ap.add_argument("--n", type=int, default=110, help="frames per clip")
    ap.add_argument("--raw", default=None, help="optional dir to save float16 depth per setting")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model = MODELS[a.model]()
    for spec in a.clips:
        clip = load_clip(spec, a.data, a.n)
        fx_gt = float(clip["K"][0, 0])
        out, timing = model.run(clip)
        res = {"model": a.model, "clip": clip["name"], "frames": int(len(clip["frames"])),
               "fx_gt": fx_gt, "timing": timing, "settings": {}}
        for name, (depth, f_used) in out.items():
            res["settings"][name] = clip_metrics(depth, clip["depth"], f_used, fx_gt, 0.1, clip["dmax"])
            if a.raw:
                os.makedirs(a.raw, exist_ok=True)
                np.savez_compressed(os.path.join(a.raw, f"{a.model}_{clip['name']}_{name}.npz"),
                                    depth=depth.astype(np.float16), f=np.asarray(f_used, np.float32))
        path = os.path.join(a.out, f"{a.model}_{clip['name']}.json")
        json.dump(res, open(path, "w"), indent=1)
        s = res["settings"]
        print(f"{a.model} {clip['name']} fx_gt={fx_gt:.1f} | " + " | ".join(
            f"{k}: AbsRel {v['abs_rel']:.4f} d1 {v['delta1']:.3f} fx {v['fx_median']:.0f}" for k, v in s.items()),
            flush=True)


if __name__ == "__main__":
    main()
