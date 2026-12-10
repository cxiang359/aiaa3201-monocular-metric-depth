"""Geometry evidence per clip (server, CPU, multiprocess): StructFocal votes + plane statistics on Depth Pro 2's
inverse depth, and vanishing-point votes on the RGB frame Depth Pro 2 saw. Raw votes are stored (not only summaries)
so features.py can re-aggregate any frame subset (sub-clip augmentation, single-frame samples) without recomputing.

Output <GEO>/<clip>.npz:
  f0 (clip focal = median of DP2's f), f_frame [T], e [T, 248] f16, W, H, T, f_gt [T] (manifest K fx; NaN if absent),
  crop_factor, sv [N, 3] structural votes (t, f, w) in [f0/3, 3 f0], fs [T, 7] plane stats (geo.struct.FSTATS),
  vv [M, 3] vanishing-point votes (t, f, w), vs [T, 3] (segments, VPs, finite VPs), r0 = R0 focal (NaN if none).

    env/bin/python code/part3/geoanchor/precompute/geo_features.py --manifest <json> [--nyu] --workers 10
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geo.struct import clip_struct, r0_focal  # noqa: E402
from geo.vanishing import vp_votes  # noqa: E402
from paths import GEO, RAW  # noqa: E402

NYU_H5 = os.path.expanduser("~/p3_data/nyu/x/val/official")


def rgb_frames(c, H, W):
    from precompute.dp2_infer import load_frames
    return [im[:H, :W] for im in load_frames(c)]


def nyu_rgb(key, window):
    from geo import _legacy  # noqa: F401
    import e7_nyu
    rgb, _ = e7_nyu.load(f"{NYU_H5}/{key}.h5")
    x0, y0, w, h = window
    return [rgb[y0:y0 + h, x0:x0 + w].copy()]


def one(job):
    c, raw, dst = job
    if os.path.exists(dst):
        return c["name"], "skip"
    try:
        z = np.load(raw)
        inv, fp, s, W, H = z["inv"], z["f"], int(z["stride"]), int(z["W"]), int(z["H"])
        f0 = float(np.median(fp))
        st = clip_struct(inv, s, W, H, f0)
        imgs = nyu_rgb(c["key"], z["window"]) if c["dataset"] == "nyu" else rgb_frames(c, H, W)
        vv, vs = [], []
        for t, im in enumerate(imgs):
            v, n = vp_votes(im, f0)
            vv += [(t, f, w) for f, w in v]
            vs.append(n)
        r0 = r0_focal(st["votes"], f0)
        f_gt = np.array([fr["K"][0] for fr in c["frames"]], np.float64) if "frames" in c else np.full(len(fp), c["f_gt"])
        np.savez_compressed(dst[:-4] + ".tmp.npz", f0=f0, f_frame=z["f_frame"], e=z["e"], W=W, H=H, T=len(fp), f_gt=f_gt[:len(fp)],
                            crop_factor=float(c.get("crop_factor", 1.0)), sv=st["votes"], fs=st["fstats"],
                            vv=np.array(vv, np.float64).reshape(-1, 3), vs=np.array(vs, np.float64),
                            r0=np.nan if r0 is None else r0)
        os.replace(dst[:-4] + ".tmp.npz", dst)
        return c["name"], "ok"
    except Exception as e:  # noqa: BLE001
        return c["name"], f"FAIL {type(e).__name__}: {e}"


def nyu_clips():
    from geo import _legacy  # noqa: F401
    import e7_nyu
    out = []
    for p in sorted(q for q in glob.glob(f"{RAW}/nyu_z*_*.npz") if not q.endswith(".tmp.npz")):
        n = os.path.basename(p)[:-4]
        zt, key = n.split("_")[1], n.split("_", 2)[2]
        out.append(dict(name=n, dataset="nyu", key=key, crop_factor=int(zt[1:]) / 10, f_gt=e7_nyu.FX_NYU))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="*", default=[])
    ap.add_argument("--nyu", action="store_true")
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--out", default=GEO)
    ap.add_argument("--split", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    clips = []
    for m in a.manifest:
        clips += json.load(open(m))
    if a.split:
        clips = [c for c in clips if c.get("split") in a.split]
    if a.nyu:
        clips += nyu_clips()
    jobs = [(c, f"{a.raw}/{c['name']}.npz", f"{a.out}/{c['name']}.npz") for c in clips
            if not os.path.exists(f"{a.out}/{c['name']}.npz")
            if os.path.exists(f"{a.raw}/{c['name']}.npz")]
    print(f"{len(jobs)} of {len(clips)} clips have a DP2 cache", flush=True)
    with Pool(a.workers) as p:
        for k, (n, st) in enumerate(p.imap_unordered(one, jobs, chunksize=1)):
            if st != "skip" and (k % 50 == 0 or st != "ok"):
                print(f"{k + 1}/{len(jobs)} {n} {st}", flush=True)
    print("GEO_DONE", flush=True)


if __name__ == "__main__":
    main()
