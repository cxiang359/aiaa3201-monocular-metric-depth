"""InFlux-Real pilot (exploratory, NOT a pre-registered test): a few validation videos, focal only (no depth GT).

The videos used here become "seen" and must be excluded from any later InFlux test (list written to
<root>/pilot_videos.json).

Fixed selection (written before any method was run on InFlux): from the 70 validation videos of InFlux v1,
  zoom videos     = GT fx span (max / min over all frames) >= 1.2  -> the 4 smallest MP4 files
  non-zoom videos = GT fx span < 1.05                              -> the 2 smallest MP4 files
Frames: T = 12 indices uniformly spaced over the video (np.linspace, rounded); long side resized to 1920 (INTER_AREA),
GT K scaled by the same factor. Frames whose LUT ground truth is extrapolated are kept but flagged.

    python scripts/influx_pilot.py select|fetch|frames [pilot]   (server env; HF_ENDPOINT=https://hf-mirror.com)
    python scripts/influx_pilot.py eval [pilot]                  (after mode_z_infer / mode_z_features / build_z_store)
    python scripts/influx_pilot.py select_val; ... fetch val; frames val   (stage-3 test, same frame protocol)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import GA, MANIFESTS  # noqa: E402

REPO = "princeton-vl/InFlux-Real"
ROOT = "/data/disk1/scratch/jzhao469/influx"
META = "/data/disk1/scratch/jzhao469/influx_meta"
T, LONG = 12, 1920
SET = sys.argv[2] if len(sys.argv) > 2 else "pilot"  # pilot | val (stage-3 test: every val video not in the pilot)
SPLIT = {"pilot": "influxpilot", "val": "influxval"}[SET]


def gt_dict():
    return json.load(open(glob.glob(f"{META}/**/gt_validation_dict_v1.json", recursive=True)[0]))


def select():
    from huggingface_hub import HfApi
    g = gt_dict()
    size = {x.path.split("/")[-1][:-4]: x.size for x in
            HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo="influx/videos")}
    span = {v: (lambda f: max(f) / min(f))([d["intrinsics_gt"]["fx"] for d in fr.values()]) for v, fr in g.items()}
    zoom = sorted((v for v in g if span[v] >= 1.2), key=lambda v: size[v])[:4]
    still = sorted((v for v in g if span[v] < 1.05), key=lambda v: size[v])[:2]
    sel = [dict(video=v, kind="zoom" if v in zoom else "nozoom", span=span[v], bytes=size[v],
                n_frames=len(g[v])) for v in zoom + still]
    os.makedirs(ROOT, exist_ok=True)
    json.dump(sel, open(f"{ROOT}/pilot_videos.json", "w"), indent=1)
    for s in sel:
        print(s)


def select_val():
    """Stage-3 test set: all 70 InFlux v1 validation videos minus the 6 pilot videos; kind by the same GT span rule
    (zoom >= 1.2, otherwise nozoom - no gap between the classes here)."""
    from huggingface_hub import HfApi
    g = gt_dict()
    pilot = {s["video"] for s in json.load(open(f"{ROOT}/pilot_videos.json"))}
    size = {x.path.split("/")[-1][:-4]: x.size for x in
            HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo="influx/videos")}
    sel = []
    for v in sorted(g):
        if v in pilot:
            continue
        fx = [d["intrinsics_gt"]["fx"] for d in g[v].values()]
        sel.append(dict(video=v, kind="zoom" if max(fx) / min(fx) >= 1.2 else "nozoom", span=max(fx) / min(fx),
                        bytes=size[v], n_frames=len(g[v])))
    json.dump(sel, open(f"{ROOT}/val_videos.json", "w"), indent=1)
    print(f"{len(sel)} videos ({sum(s['kind'] == 'zoom' for s in sel)} zoom), {sum(s['bytes'] for s in sel) / 1e9:.1f} GB")


def fetch():
    from huggingface_hub import hf_hub_download
    for s in json.load(open(f"{ROOT}/{SET}_videos.json")):
        p = hf_hub_download(REPO, f"influx/videos/{s['video']}.mp4", repo_type="dataset", cache_dir=f"{ROOT}/hf")
        print(s["video"], p, os.path.getsize(p) // 2**20, "MiB", flush=True)


def frames():
    import cv2
    from huggingface_hub import hf_hub_download
    g = gt_dict()
    man = []
    for s in json.load(open(f"{ROOT}/{SET}_videos.json")):
        v = s["video"]
        try:  # cache only: the 2026-12-10 val download stopped at 58/64 under HF rate limiting (PREREG_stage3 deviation)
            p = hf_hub_download(REPO, f"influx/videos/{v}.mp4", repo_type="dataset", cache_dir=f"{ROOT}/hf",
                                local_files_only=True)
        except Exception:
            print(f"{v}: not downloaded - SKIP", flush=True)
            continue
        n = len(g[v])
        idx = sorted(set(np.round(np.linspace(0, n - 1, T)).astype(int).tolist()))
        cap = cv2.VideoCapture(p)
        nc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want, got, t = set(idx), {}, 0
        while len(got) < len(want):
            ok, im = cap.read()
            if not ok:
                break
            if t in want:
                got[t] = im
            t += 1
        cap.release()
        if len(got) != len(want):
            print(f"{v}: decoded {len(got)}/{len(want)} (cv2 frame count {nc}, GT frames {n}) - SKIP", flush=True)
            continue
        os.makedirs(f"{ROOT}/png", exist_ok=True)
        fr = []
        for t in idx:
            im = got[t]
            h0, w0 = im.shape[:2]
            sc = LONG / max(h0, w0)
            W, H = round(w0 * sc), round(h0 * sc)
            cv2.imwrite(f"{ROOT}/png/{v}_{t:05d}.png", cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA))
            d = g[v][str(t)]
            k = d["intrinsics_gt"]
            fr.append(dict(key=f"{t:05d}", rgb=f"{ROOT}/png/{v}_{t:05d}.png", full=[W, H], crop=[0, 0, W, H],
                           resize="none", post={}, focal_mm=d["lens_metadata"]["focal_length_mm"],
                           extrapolated=d["intrinsics_gt_extrapolated"] != k, orig=[w0, h0],
                           K=[k["fx"] * sc, k["fy"] * sc, k["cx"] * sc, k["cy"] * sc]))
        for f in fr:
            f["zoom"] = f["K"][0] / fr[0]["K"][0]
        man.append(dict(name=f"influx_{v}", frames=fr, traj=s["kind"], zooms=[f["zoom"] for f in fr], W=fr[0]["full"][0],
                        H=fr[0]["full"][1], mode="Z", split=SPLIT, group="IR-" + s["kind"], source=v, dataset="influx"))
        print(f"{v}: {len(fr)} frames {w0}x{h0} -> {W}x{H}, fx {fr[0]['K'][0]:.0f}..{fr[-1]['K'][0]:.0f}", flush=True)
    json.dump(man, open(f"{MANIFESTS}/z_{SPLIT}.json", "w"))
    print(f"manifest: {len(man)} sequences -> {MANIFESTS}/z_{SPLIT}.json")


def evaluate():
    from geoanchor import unified as U
    from run_eval_u import z_focals
    from run_eval_z import RUNS as ZRUNS, apply_calib, baselines, run_tf
    from train_z import load
    d = load(SPLIT)
    man = {c["name"]: c for c in json.load(open(f"{MANIFESTS}/z_{SPLIT}.json"))}
    X = baselines(d)
    X = {k: X[k] for k in ("B0", "B1", "FT2", "E6")}
    tf = json.load(open(f"{ZRUNS}/select_tf.json"))["config"]
    x, rms = run_tf(d, tf)
    X["TF"], _ = apply_calib(x, rms, X["B1"], json.load(open(f"{ZRUNS}/calib_TF.json")))
    XU, _ = z_focals(d)
    X.update({k: XU[k] for k in ("U_max_all", "U_max_ratio", "U_ft2_all", "U_ft2_ratio", "U_struct_all")})
    methods = list(X)
    rows = []
    for n, m in enumerate(d["meta"]):
        c = man[m["name"]]
        for t in range(m["T"]):
            f = c["frames"][t]
            fov = 2 * np.degrees(np.arctan(m["W"] / 2 / f["K"][0]))
            rows.append(dict(video=c["source"], kind=c["traj"], t=t, hfov=fov, extrap=f["extrapolated"],
                             zoom=f["zoom"], **{k: float(np.expm1(X[k][n, t] - d["gt"][n, t])) for k in methods}))
    res = dict(n_frames=len(rows), rows=rows, edges={m["name"]: [m["edges"], m["edges_tried"]] for m in d["meta"]})

    def table(sel, label):
        R = [r for r in rows if sel(r)]
        if not R:
            return
        print(f"{label:28s} n={len(R):3d} " + "  ".join(
            f"{k} {100 * np.median([abs(r[k]) for r in R]):5.1f}({100 * np.median([r[k] for r in R]):+5.1f})" for k in methods))
    print("median |focal error| % (signed median) per frame; non-extrapolated GT only")
    ok = lambda r: not r["extrap"]  # noqa: E731
    table(lambda r: ok(r) and r["kind"] == "zoom", "zoom videos")
    table(lambda r: ok(r) and r["kind"] == "nozoom", "non-zoom videos")
    table(lambda r: ok(r) and r["hfov"] >= 20, "HFoV >= 20 deg")
    table(lambda r: ok(r) and r["hfov"] < 20, "HFoV < 20 deg")
    for v in dict.fromkeys(r["video"] for r in rows):
        table(lambda r, v=v: ok(r) and r["video"] == v, v[:28])
    print("extrapolated-GT frames:", sum(r["extrap"] for r in rows), "edges accepted/tried:", res["edges"])
    os.makedirs(f"{GA}/u_runs", exist_ok=True)
    json.dump(res, open(f"{GA}/u_runs/influx_{SET}.json", "w"), indent=1)


if __name__ == "__main__":
    dict(select=select, select_val=select_val, fetch=fetch, frames=frames, eval=evaluate)[sys.argv[1]]()
