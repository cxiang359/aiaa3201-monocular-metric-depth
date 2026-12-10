"""Train the GeoAnchor mode-V focal module on the feature store (train split; val for model selection only).

    env/bin/python code/part3/geoanchor/train.py --cfg code/part3/geoanchor/configs/min.yaml --run min_s0
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data.splits import assert_no_leak  # noqa: E402
from geoanchor.features import DC, DF  # noqa: E402
from geoanchor.losses import geoanchor_loss  # noqa: E402
from geoanchor.models import GeoAnchorV  # noqa: E402
from paths import MANIFESTS, RUNS, STORE  # noqa: E402


def load_cfg(path):
    cfg = yaml.safe_load(open(path))
    if "inherit" in cfg:
        base = load_cfg(os.path.join(os.path.dirname(path), cfg.pop("inherit")))
        for k, v in cfg.items():
            base[k] = {**base.get(k, {}), **v} if isinstance(v, dict) else v
        cfg = base
    return cfg


def build_model(cfg):
    m = cfg["model"]
    return GeoAnchorV(DF, DC, hid=m["hid"], depth=m["depth"], use_e=m["use_e"], use_vp=m["use_vp"], init=m["init"],
                      dropout=m["dropout"], sigma0=m["sigma0"], pool=m.get("pool", "weighted"), bound=m.get("bound"))


def select_features(d, cfg):
    """Ablations that remove inputs: zero the corresponding columns (the standardiser then sees constants)."""
    drop = cfg.get("drop", [])
    d = dict(d)
    if "geo" in drop:  # geometry off: only log(f_frame/f0) per frame and image-size context
        xf = torch.zeros_like(d["xf"])
        xf[..., 0] = d["xf"][..., 0]
        d["xf"] = xf
        xc = torch.zeros_like(d["xc"])
        xc[:, 17:22] = d["xc"][:, 17:22]  # log(f0/W), H/W, log T, mean / std of log(f_frame/f0)
        d["xc"] = xc
        d["anchors"] = torch.zeros_like(d["anchors"])
    if "vp" in drop:
        d["xf"] = d["xf"].clone()
        d["xf"][..., 4:7] = 0
        d["xf"][..., 15:18] = 0
        d["xc"] = d["xc"].clone()
        d["xc"][:, 8:14] = 0
        d["xc"][:, -16:] = 0
        d["anchors"] = d["anchors"].clone()
        d["anchors"][:, [1, 3]] = 0
    if "abs" in drop:  # absolute field-of-view cues that let the model memorise the training camera
        d["xc"] = d["xc"].clone()
        d["xc"][:, 17:19] = 0  # log(f0/W), H/W
    if "shape_err" in drop:
        d["xf"] = d["xf"].clone()
        d["xf"][..., 9:11] = 0
        d["xc"] = d["xc"].clone()
        d["xc"][:, 16] = 0
    return d


def sample_weights(meta, unit_share):
    unit = torch.tensor([m["crop_factor"] == 1.0 for m in meta])
    w = torch.ones(len(meta))
    p_unit = unit.float().mean().item()
    if 0 < p_unit < 1:
        w[unit] = unit_share / p_unit
        w[~unit] = (1 - unit_share) / (1 - p_unit)
    return w


@torch.no_grad()
def predict(model, d, dev, bs=4096):
    model.eval()
    D, S = [], []
    for i in range(0, len(d["y"]), bs):
        sl = slice(i, i + bs)
        de, sg, _ = model(d["xf"][sl].to(dev), d["mask"][sl].to(dev), d["xc"][sl].to(dev), d["e"][sl].float().to(dev),
                          d["anchors"][sl].to(dev))
        D.append(de.cpu())
        S.append(sg.cpu())
    return torch.cat(D), torch.cat(S)


def val_report(delta, y, meta):
    err, err0 = (delta - y).abs(), y.abs()
    out = {}
    for name, sel in (("all", lambda m: True), ("z1", lambda m: m["crop_factor"] == 1.0),
                      ("z>1", lambda m: m["crop_factor"] > 1.0), ("single", lambda m: m["T"] == 1)):
        k = torch.tensor([sel(m) for m in meta])
        if k.any():
            out[name] = dict(err=float(err[k].median()) * 100, err0=float(err0[k].median()) * 100,
                             worse=float((err[k] > err0[k] + math.log(1.01)).float().mean()) * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    man = []
    for mname in cfg["data"].get("manifests", ["train"]):
        man += json.load(open(f"{MANIFESTS}/{mname}.json"))
    assert_no_leak(man)
    out = f"{RUNS}/{a.run}"
    os.makedirs(out, exist_ok=True)
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump(dict(cfg=cfg, seed=a.seed, commit=commit or "n/a (code synced by rsync)"), open(f"{out}/config.json", "w"),
              indent=1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sfx = cfg["data"].get("store_suffix", "")
    tr = select_features(torch.load(f"{STORE}/train{sfx}.pt", weights_only=False), cfg)
    va = select_features(torch.load(f"{STORE}/val{sfx}.pt", weights_only=False), cfg)
    f_type = cfg["loss"].get("f_type", "smooth_l1")
    model = build_model(cfg)
    model.fit_norm(tr["xf"], tr["mask"], tr["xc"], tr["e"].float())
    model.to(dev)
    o = cfg["optim"]
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["wd"])
    steps = o["epochs"] * math.ceil(len(tr["y"]) / o["bs"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=o["lr"], total_steps=steps, pct_start=0.1)
    w = sample_weights(tr["meta"], cfg["data"]["unit_share"])
    lam = tuple(cfg["loss"][k] for k in ("nll", "noharm", "over"))
    best, log = None, []
    for ep in range(o["epochs"]):
        model.train()
        perm = torch.multinomial(w, len(w), replacement=True)
        t0, tot = time.time(), 0.0
        for i in range(0, len(perm), o["bs"]):
            b = perm[i:i + o["bs"]]
            de, sg, _ = model(tr["xf"][b].to(dev), tr["mask"][b].to(dev), tr["xc"][b].to(dev), tr["e"][b].float().to(dev),
                              tr["anchors"][b].to(dev))
            loss, parts = geoanchor_loss(de, sg, tr["y"][b].to(dev), lam=lam, f_type=f_type)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        dv, sv = predict(model, va, dev)
        vl, _ = geoanchor_loss(dv, sv, va["y"], lam=lam, f_type=f_type)
        rep = val_report(dv, va["y"], va["meta"])
        # selection: val loss (same objective as training, includes no-harm and over-correction terms)
        score = vl.item()
        log.append(dict(epoch=ep, train_loss=tot / len(perm), val_loss=score, val=rep, sec=time.time() - t0))
        if best is None or score < best:
            best = score
            torch.save(dict(state=model.state_dict(), cfg=cfg, epoch=ep), f"{out}/best.pt")
        if ep % max(1, o["epochs"] // 10) == 0 or ep == o["epochs"] - 1:
            print(f"ep {ep:3d} train {tot / len(perm):.4f} val {score:.4f}  " +
                  "  ".join(f"{k}: err {v['err']:.1f}% (dp2 {v['err0']:.1f}%) worse {v['worse']:.1f}%"
                            for k, v in rep.items()), flush=True)
    json.dump(log, open(f"{out}/log.json", "w"), indent=1)
    print(f"best val loss {best:.4f} -> {out}/best.pt", flush=True)


if __name__ == "__main__":
    main()
