"""E1 v2 driver: geometry check + focal recovery from GT right angles on several datasets (e1_planes.py, e1_data.py).

    python part3/structfocal/e1_multi.py --sets arkit tum bonn eth3d kitti sintel \
        --out results/figures/part3/structfocal/e1_multi
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from e1_data import LOADERS  # noqa: E402
from e1_planes import run_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(LOADERS))
    ap.add_argument("--out", default="results/figures/part3/structfocal/e1_multi")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import e1_planes
    e1_planes.RNG = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    for s in a.sets:
        res, allrows = [], {}
        for clip in LOADERS[s]():
            t0 = time.time()
            summ, rows = run_clip(clip["name"], clip["f"], None, clip["frames"])
            summ["kind"] = clip["kind"]
            summ["sec"] = round(time.time() - t0, 1)
            res.append(summ)
            allrows[clip["name"]] = rows
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)
        json.dump(res, open(os.path.join(a.out, f"{s}_summary.json"), "w"), indent=1)
        json.dump(allrows, open(os.path.join(a.out, f"{s}_pairs.json"), "w"))


if __name__ == "__main__":
    main()
