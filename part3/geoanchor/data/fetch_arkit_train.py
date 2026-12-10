"""Download a fixed random subset of the ARKitScenes depth-upsampling *Training* fold (RGB + GT depth + intrinsics).

Only the official Training fold is used; every dev / test clip of the project comes from the Validation fold, and
data/splits.py refuses any overlap of video or visit ids. Keeps wide/*.png, highres_depth/*.png and the matching
wide_intrinsics/*.pincam; drops the low-res depth and confidence maps.

    ~/p3_gap/env/bin/python part3/geoanchor/data/fetch_arkit_train.py --out ~/p3_data/arkit_train --n 480
"""
import argparse
import io
import os
import random
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

CDN = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
SPLITS = "https://raw.githubusercontent.com/apple/ARKitScenes/main/depth_upsampling/upsampling_train_val_splits.csv"


def fetch(url, dst):
    subprocess.run(["curl", "-sL", "--fail", "--retry", "3", url, "-o", dst], check=True)


def one(vid, out, tmp):
    d = f"{out}/{vid}"
    if os.path.exists(f"{d}/.done"):
        return vid, "skip"
    try:
        zp, wp = f"{tmp}/{vid}.zip", f"{tmp}/{vid}_wi.zip"
        fetch(f"{CDN}/upsampling/Training/{vid}.zip", zp)
        fetch(f"{CDN}/raw/Training/{vid}/wide_intrinsics.zip", wp)
        for sub in ("wide", "highres_depth", "wide_intrinsics"):
            os.makedirs(f"{d}/{sub}", exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                parts = n.split("/")
                if len(parts) == 3 and parts[1] in ("wide", "highres_depth") and parts[2]:
                    with open(f"{d}/{parts[1]}/{parts[2]}", "wb") as f:
                        f.write(z.read(n))
        with zipfile.ZipFile(wp) as z:
            for n in z.namelist():
                if n.endswith(".pincam"):
                    with open(f"{d}/wide_intrinsics/{os.path.basename(n)}", "wb") as f:
                        f.write(z.read(n))
        os.remove(zp)
        os.remove(wp)
        open(f"{d}/.done", "w").close()
        return vid, "ok"
    except Exception as e:  # noqa: BLE001
        shutil.rmtree(d, ignore_errors=True)
        return vid, f"FAIL {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/p3_data/arkit_train"))
    ap.add_argument("--n", type=int, default=480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmp = f"{a.out}/_tmp"
    os.makedirs(tmp, exist_ok=True)
    csv = f"{a.out}/upsampling_train_val_splits.csv"
    if not os.path.exists(csv):
        fetch(SPLITS, csv)
    rows = [l.strip().split(",") for l in open(csv)][1:]
    train = sorted(r for r in rows if r[2] == "Training")
    random.Random(a.seed).shuffle(train)
    pick = train[: a.n]
    with open(f"{a.out}/selected.csv", "w") as f:
        f.write("video_id,visit_id,fold\n")
        for r in pick:
            f.write(",".join(r) + "\n")
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (vid, st) in enumerate(ex.map(lambda r: one(r[0], a.out, tmp), pick)):
            print(f"{i + 1}/{len(pick)} {vid} {st}", flush=True)
    print("FETCH_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
