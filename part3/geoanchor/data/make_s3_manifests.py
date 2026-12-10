"""Stage-3 test manifests from the 18 ARKitScenes Validation videos of never-used visits (data/fetch_arkit_s3.py).
Generated once, frozen before any stage-3 test result (PREREG_stage3.md).

  manifests/s3.json    V clips exactly as the E2 test (e0_pack.arkit n = 30 evenly spaced depth frames, native
                       1920 x 1440, centre crop without resize at 1.0 / 1.5 / 2.0); split "s3", sub "arkit_s3"
  manifests/z_s3.json  Mode Z PZ-A (2 source frames per video x 2 sequences, T = 9, the four evaluation trajectories)
                       and PZ-D identity controls, exactly as the stage-2 test generator (rng seed 3000)

Requires the symlink ~/p3_data/arkit_s3 -> /data/disk1/scratch/jzhao469/arkit_val_s3.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geo import _legacy  # noqa: E402,F401
from data.make_zoom_manifest import arkit_source, identity_controls, pure_zoom  # noqa: E402
from paths import DATA, MANIFESTS  # noqa: E402
import e0_pack  # noqa: E402

S3 = "/data/disk1/scratch/jzhao469/arkit_val_s3"


def main():
    assert os.path.realpath(f"{DATA}/arkit_s3") == S3, "make the ~/p3_data/arkit_s3 symlink first"
    used = {c.get("vid") for m in ("dev", "test", "z_dev", "z_test") for c in json.load(open(f"{MANIFESTS}/{m}.json"))}
    used |= {c.get("source") for m in ("z_dev", "z_test") for c in json.load(open(f"{MANIFESTS}/{m}.json"))}
    base = e0_pack.arkit(None, sub="arkit_s3")
    v = [dict(c, split="s3") for c in e0_pack.crop_clips(base, [1.0, 1.5, 2.0], None)]
    assert not ({c["vid"] for c in v} & used)
    json.dump(v, open(f"{MANIFESTS}/s3.json", "w"))
    rng = np.random.default_rng(3000)
    src = []
    for vid in sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{S3}/*/.done")):
        d = f"{S3}/{vid}"
        fr = [dict(key=os.path.basename(p)[:-4], rgb=p) for p in sorted(glob.glob(f"{d}/wide/*.png"))]
        intr = {os.path.basename(p)[:-7]: p for p in glob.glob(f"{d}/wide_intrinsics/*.pincam")}
        if len(fr) < 2 or not intr:
            continue
        keys = sorted(intr, key=lambda k: float(k.split("_")[1]))
        kt = np.array([float(k.split("_")[1]) for k in keys])
        pick = [fr[i] for i in np.linspace(0, len(fr) - 1, 2).round().astype(int)]
        for f in pick:
            kk = f["key"] if f["key"] in intr else keys[int(np.abs(kt - float(f["key"].split("_")[1])).argmin())]
            f["K"] = list(np.loadtxt(intr[kk])[2:])
        s, W, H = arkit_source(S3, vid, pick)
        src.append((vid, s, W, H))
    z = pure_zoom(src, rng, 2, False, "zs3ark", "s3", dict(dataset="arkit"))
    z += identity_controls(src, rng, "zs3ark", "s3", dict(dataset="arkit"))
    assert not ({c["source"] for c in z} & used)
    missing = [f[k] for c in z for f in c["frames"] for k in ("rgb", "depth") if f.get(k) and not os.path.exists(f[k])]
    assert not missing, missing[:3]
    json.dump(z, open(f"{MANIFESTS}/z_s3.json", "w"))
    print(f"s3: {len(v)} V clips ({len(base)} videos); z_s3: {len(z)} sequences "
          f"({sum(c['group'] == 'PZ-A' for c in z)} PZ-A, {sum(c['group'] == 'PZ-D' for c in z)} PZ-D)")


if __name__ == "__main__":
    main()
