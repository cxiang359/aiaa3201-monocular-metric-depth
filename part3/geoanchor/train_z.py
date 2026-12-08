"""Train learned Mode Z (Z-L1 / L2 / L3) on the Z store; train split for gradients, val for checkpoint selection.

The TF configuration (anchor set, TF level, eta, tau, robust) is frozen from the dev selection (`select_tf.json`,
written by run_eval_z.py --experiment tf) and is the zero-initialised starting point of every learned level.
Checkpoint metric (fixed in PREREG_stage2.md): val loss = L_f + 0.5 L_seq + 1.0 L_nh (bias terms excluded).

    env/bin/python code/part3/geoanchor/train_z.py --level 1 --run z_l1_s0 --seed 0 [--init z_l2_s0]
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geoanchor.graph_z import ModeZ  # noqa: E402
from geoanchor.losses_z import mode_z_loss  # noqa: E402
from paths import GA  # noqa: E402

STORE, RUNS = f"{GA}/z_store", f"{GA}/z_runs"
FIELDS = ("anchors", "amask", "stats", "xf", "fmask", "edge_index", "edge_l", "edge_stats", "xe", "emask", "gt")


def load(split, dev="cpu"):
    d = torch.load(f"{STORE}/{split}.pt", weights_only=False)
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}


def batch(d, idx):
    return {k: d[k][idx] for k in FIELDS}


def build(cfg, df, de):
    return ModeZ(df, de, cfg["tf"], level=cfg["level"], hid=cfg["hid"], dropout=cfg["dropout"],
                 b_max=math.log(cfg["b_max_ratio"]), eta=cfg["tf"]["eta"], robust=cfg["tf"].get("robust"))


@torch.no_grad()
def evaluate(model, d, level, bs=512):
    model.eval()
    xs, L = [], []
    for i in range(0, len(d["gt"]), bs):
        b = batch(d, slice(i, i + bs))
        x, aux = model(b)
        _, p = mode_z_loss(x, b, aux, level=1)
        L.append((p["f"] + 0.5 * p["seq"] + 1.0 * p["nh"]) * len(b["gt"]))
        xs.append(x)
    return sum(L) / len(d["gt"]), torch.cat(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="run to initialise from (level 3 starts from level 2)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    tf = json.load(open(f"{RUNS}/select_tf.json"))["config"]
    cfg = dict(level=a.level, tf=tf, hid=64, dropout=0.1, b_max_ratio=1.05, lr=a.lr, wd=1e-4, bs=32,
               epochs=a.epochs, patience=a.patience, seed=a.seed, init=a.init,
               loss=dict(focal=1.0, sequence=0.5, no_harm=1.0, edge=0.2, bias=0.1))
    out = f"{RUNS}/{a.run}"
    os.makedirs(out, exist_ok=True)
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump(dict(cfg=cfg, commit=commit or "rsync"), open(f"{out}/config.json", "w"), indent=1)
    tr, va = load("train"), load("val")
    model = build(cfg, tr["xf"].shape[-1], tr["xe"].shape[-1]).double()
    model.fit_norm(tr["xf"], tr["fmask"], tr["xe"], tr["emask"])
    if a.init:
        ck = torch.load(f"{RUNS}/{a.init}/best.pt", weights_only=False)
        model.load_state_dict(ck["state"])
    params = [p for n, p in model.named_parameters() if a.level >= 2 or n.startswith("edge.")]
    if a.level == 3 and a.init:  # plan 8.1: L3 from L2, bias head first; the rest keeps training at a lower rate
        params = [dict(params=[p for n, p in model.named_parameters() if not n.startswith("edge.mlp.5")], lr=a.lr * 0.1),
                  dict(params=[p for n, p in model.named_parameters() if n.startswith("edge.mlp.5")], lr=a.lr)]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    v0, _ = evaluate(model, va, a.level)
    torch.save(dict(state=model.state_dict(), cfg=cfg, epoch=-1, val=v0), f"{out}/best.pt")
    print(f"val loss at initialisation (= TF configuration{' / ' + a.init if a.init else ''}): {v0:.5f}", flush=True)
    best, bad, log = v0, 0, []
    w = (1.0, 0.5, 1.0, 0.2, 0.1)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(tr["gt"]))
        t0, tot, nanb = time.time(), [], 0
        for i in range(0, len(perm), cfg["bs"]):
            b = batch(tr, perm[i:i + cfg["bs"]])
            x, aux = model(b)
            loss, parts = mode_z_loss(x, b, aux, w, level=a.level)
            if not torch.isfinite(loss):
                nanb += 1
                continue
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot.append(loss.item())
        vl, xv = evaluate(model, va, a.level)
        with torch.no_grad():
            m = va["fmask"]
            e = torch.expm1(xv - va["gt"]).abs()[m]
            e0 = torch.expm1(va["anchors"][..., 0] - va["gt"]).abs()[m]
            _, aux = model(batch(va, slice(0, len(va["gt"]))))
            ew = aux["edge_w"][va["emask"]]
            bias = aux["bias"][va["emask"]] if aux["bias"] is not None else torch.zeros(1)
        rec = dict(epoch=ep, train=float(np.mean(tot)), val=vl, val_focal_err_median=float(e.median()),
                   val_dp2_err_median=float(e0.median()), val_worse_frac=float((e > e0 + 0.01).double().mean()),
                   edge_w_q=[float(q) for q in torch.quantile(ew, torch.tensor([0.1, 0.5, 0.9], dtype=ew.dtype))],
                   bias_mean=float(bias.mean()), bias_sat=float((bias.abs() > 0.95 * math.log(1.05)).double().mean()),
                   nan_batches=nanb, grad_norm=float(gn), sec=time.time() - t0)
        log.append(rec)
        print(f"ep {ep} train {rec['train']:.4f} val {vl:.5f} focal med {100 * rec['val_focal_err_median']:.2f}% "
              f"(dp2 {100 * rec['val_dp2_err_median']:.2f}%) worse {100 * rec['val_worse_frac']:.1f}% "
              f"edge_w q {np.round(rec['edge_w_q'], 3).tolist()} bias {rec['bias_mean']:+.4f} sat {rec['bias_sat']:.2f}",
              flush=True)
        if vl < best - 1e-6:
            best, bad = vl, 0
            torch.save(dict(state=model.state_dict(), cfg=cfg, epoch=ep, val=vl), f"{out}/best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True)
                break
    json.dump(dict(val_init=v0, best=best, log=log), open(f"{out}/log.json", "w"), indent=1)
    print(f"best val {best:.5f} (init {v0:.5f})", flush=True)


if __name__ == "__main__":
    main()
