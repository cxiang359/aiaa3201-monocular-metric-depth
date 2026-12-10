"""Stage-3 ARKitScenes test videos: depth-upsampling Validation videos whose VISIT was never used (not dev, not E2
test, not the stage-2 test videos of fetch_val.py, not those videos' visits). Same files and layout as fetch_val.py.

    python3 data/fetch_arkit_s3.py /data/disk1/scratch/jzhao469/arkit_val_s3
"""
import os
import random
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

CDN = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
S2 = "/data/disk1/scratch/jzhao469/arkit_val_new"
OUT = sys.argv[1]
used = set(os.listdir(os.path.expanduser("~/p3_data/arkit"))) | set(os.listdir(os.path.expanduser("~/p3_data/arkit_test")))
rows = [l.strip().split(",") for l in open(os.path.expanduser("~/p3_data/arkit_train/upsampling_train_val_splits.csv"))][1:]
used_visits = {r[1] for r in rows if r[0] in used}
val = sorted(r for r in rows if r[2] == "Validation" and r[0] not in used and r[1] not in used_visits)
random.Random(0).shuffle(val)  # identical to fetch_val.py; its first 120 are the stage-2 test
s2 = [l.split(",")[0] for l in open(f"{S2}/selected.csv")][1:]
assert [r[0] for r in val[:len(s2)]] == s2
s2_visits = {r[1] for r in rows if r[0] in s2}
pick = [r for r in val[len(s2):] if r[1] not in s2_visits]
os.makedirs(f"{OUT}/_tmp", exist_ok=True)
open(f"{OUT}/selected.csv", "w").write("video_id,visit_id,fold\n" + "".join(",".join(r) + "\n" for r in pick))
print(f"{len(val) - len(s2)} unused after stage 2; {len(pick)} from visits never used", flush=True)


def one(r):
    vid = r[0]
    d = f"{OUT}/{vid}"
    if os.path.exists(f"{d}/.done"):
        return vid, "skip"
    try:
        zp, wp = f"{OUT}/_tmp/{vid}.zip", f"{OUT}/_tmp/{vid}_wi.zip"
        subprocess.run(["curl", "-sL", "--fail", "--retry", "3", f"{CDN}/upsampling/Validation/{vid}.zip", "-o", zp], check=True)
        subprocess.run(["curl", "-sL", "--fail", "--retry", "3", f"{CDN}/raw/Validation/{vid}/wide_intrinsics.zip", "-o", wp], check=True)
        for s in ("wide", "highres_depth", "wide_intrinsics"):
            os.makedirs(f"{d}/{s}", exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                p = n.split("/")
                if len(p) == 3 and p[1] in ("wide", "highres_depth") and p[2]:
                    open(f"{d}/{p[1]}/{p[2]}", "wb").write(z.read(n))
        with zipfile.ZipFile(wp) as z:
            for n in z.namelist():
                if n.endswith(".pincam"):
                    open(f"{d}/wide_intrinsics/{os.path.basename(n)}", "wb").write(z.read(n))
        os.remove(zp)
        os.remove(wp)
        open(f"{d}/.done", "w").close()
        return vid, "ok"
    except Exception as e:
        return vid, f"FAIL {e}"


with ThreadPoolExecutor(6) as ex:
    for k, (v, s) in enumerate(ex.map(one, pick)):
        print(f"{k + 1}/{len(pick)} {v} {s}", flush=True)
print("FETCH_DONE", flush=True)
