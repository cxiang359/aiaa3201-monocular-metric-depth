"""InFlux++ Synth (CC BY 4.0): the only zoom VIDEOS with metric depth. Stage-3 test U7 (STAGE3_PLAN.md).

Fixed selection (before any method is run on these data): among the *_full partitions (depth available), videos whose
GT per-frame focal span (max / min fx over the 240 frames) >= 1.2; seed 0 shuffle; first 6 indoors_full + first 6
nature_full. Frames: T = 12 uniformly spaced over the 240 (same protocol as InFlux-Real), native 1280 x 720.

    python data/influx_synth.py camview   # download camview.tar.gz of every *_full video (~50 KB each)
    python data/influx_synth.py select
    python data/influx_synth.py fetch     # Image.tar.gz + DepthSharp.tar.gz of the selected videos
"""
import json
import os
import random
import sys
import tarfile

import numpy as np

REPO = "princeton-vl/InFlux-Synth"
ROOT = "/data/disk1/scratch/jzhao469/influx_synth"
PARTS = ("indoors_full", "nature_full")
N_PER = 6  # 15 planned; cut to 6 per partition (2026-12-10 10:35, download rate ~2.4 MB/s, before any selection)


def videos():
    from huggingface_hub import HfApi
    api = HfApi()
    return {p: sorted(x.path.split("/")[-1] for x in api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=p))
            for p in PARTS}


def camview():
    from huggingface_hub import hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    V = videos()
    os.makedirs(f"{ROOT}/camview", exist_ok=True)

    def one(pv):
        p, v = pv
        d = f"{ROOT}/camview/{v}"
        if os.path.exists(f"{d}/.done"):
            return
        f = hf_hub_download(REPO, f"{p}/{v}/camview.tar.gz", repo_type="dataset", cache_dir=f"{ROOT}/hf")
        os.makedirs(d, exist_ok=True)
        with tarfile.open(f) as t:
            t.extractall(d)
        open(f"{d}/.done", "w").close()
    jobs = [(p, v) for p in PARTS for v in V[p]]
    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(one, jobs)):
            if k % 100 == 0:
                print(f"{k + 1}/{len(jobs)}", flush=True)
    json.dump(V, open(f"{ROOT}/videos.json", "w"))
    print("CAMVIEW_DONE", len(jobs), flush=True)


def focals(v):
    fs = sorted(f for r, _, ff in os.walk(f"{ROOT}/camview/{v}") for f in [os.path.join(r, x) for x in ff]
                if f.endswith(".npz"))
    return np.array([float(np.load(f)["K"][0, 0]) for f in fs]), fs


def select():
    V = json.load(open(f"{ROOT}/videos.json"))
    sel = []
    for p in PARTS:
        ok = []
        for v in V[p]:
            fx, _ = focals(v)
            if len(fx) and fx.max() / fx.min() >= 1.2:
                ok.append((v, float(fx.max() / fx.min())))
        random.Random(0).shuffle(ok)
        print(f"{p}: {len(ok)} of {len(V[p])} videos zoom >= 1.2x")
        sel += [dict(part=p, video=v, span=s) for v, s in ok[:N_PER]]
    json.dump(sel, open(f"{ROOT}/selected.json", "w"), indent=1)
    for s in sel:
        print(s)


def fetch():
    from huggingface_hub import hf_hub_download
    for s in json.load(open(f"{ROOT}/selected.json")):
        for f in ("Image.tar.gz", "DepthSharp.tar.gz"):
            d = f"{ROOT}/data/{s['video']}/{f.split('.')[0]}"
            if os.path.exists(f"{d}/.done"):
                continue
            p = hf_hub_download(REPO, f"{s['part']}/{s['video']}/{f}", repo_type="dataset", cache_dir=f"{ROOT}/hf")
            os.makedirs(d, exist_ok=True)
            with tarfile.open(p) as t:
                t.extractall(d)
            os.remove(os.path.realpath(p))
            open(f"{d}/.done", "w").close()
            print(s["video"], f, flush=True)
    print("SYNTH_FETCH_DONE", flush=True)


def frames():
    """Mode Z manifest (split influxsynth): 12 frames uniformly over 1..240; RGB PNG as rendered; GT depth (DepthSharp,
    metres, camera Z) written as float32 TIFF for the existing evaluator; K from camview (pinhole, 1280 x 720)."""
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from paths import MANIFESTS
    man = []
    for s in json.load(open(f"{ROOT}/selected.json")):
        v = s["video"]
        d = f"{ROOT}/data/{v}"
        if not (os.path.exists(f"{d}/Image/.done") and os.path.exists(f"{d}/DepthSharp/.done")):
            print(v, "not downloaded - SKIP", flush=True)
            continue
        idx = np.round(np.linspace(1, 240, 12)).astype(int)
        fr = []
        for t in idx:
            k = np.load(f"{ROOT}/camview/{v}/camview/camview_1_0_{t:04d}_0.npz")["K"]
            dep = np.load(f"{d}/DepthSharp/DepthSharp/DepthSharp_1_0_{t:04d}_0.npy").astype(np.float32)
            dp = f"{d}/gt_{t:04d}.tif"
            cv2.imwrite(dp, dep)
            H, W = dep.shape
            fr.append(dict(key=f"{t:04d}", rgb=f"{d}/Image/Image/Image_1_0_{t:04d}_0.png", full=[W, H],
                           crop=[0, 0, W, H], resize="none", post={}, depth=dp, depth_scale=1.0,
                           K=[float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])]))
        for f in fr:
            f["zoom"] = f["K"][0] / fr[0]["K"][0]
        ds = "ifs_indoor" if s["part"].startswith("indoors") else "ifs_nature"
        man.append(dict(name=f"ifs_{v}", frames=fr, traj="synth", zooms=[f["zoom"] for f in fr], W=fr[0]["full"][0],
                        H=fr[0]["full"][1], mode="Z", split="influxsynth", group="IFS", source=v, dataset=ds))
        print(v, ds, "fx", round(fr[0]["K"][0]), "..", round(fr[-1]["K"][0]), flush=True)
    json.dump(man, open(f"{MANIFESTS}/z_influxsynth.json", "w"))
    print(f"manifest: {len(man)} sequences")


if __name__ == "__main__":
    dict(camview=camview, select=select, fetch=fetch, frames=frames)[sys.argv[1]]()
