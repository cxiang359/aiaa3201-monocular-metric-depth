"""E7 data check (plan section 21): compare the FastDepth/HF NYU test h5 files with the official
nyu_depth_v2_labeled.mat (RGB and filled depth, image by image, 1-based index = h5 file name).

    python part3/structfocal/e7_verify.py ~/p3_nyu_local/nyu_depth_v2_labeled.mat <dir with the 654 .h5>
"""
import glob
import json
import os
import sys

import h5py
import numpy as np


def main():
    mat, h5dir = sys.argv[1], sys.argv[2]
    M = h5py.File(mat, "r")
    rows = []
    for f in sorted(glob.glob(f"{h5dir}/*.h5")):
        i = int(os.path.basename(f)[:-3]) - 1
        with h5py.File(f, "r") as h:
            rgb, d = np.array(h["rgb"]), np.array(h["depth"]).astype(np.float64)
        rgb_o = np.asarray(M["images"][i]).transpose(0, 2, 1)  # C,W,H -> C,H,W
        d_o = np.asarray(M["depths"][i]).T.astype(np.float64)
        rows.append(dict(i=i + 1, rgb_equal=bool(np.array_equal(rgb, rgb_o)),
                         rgb_maxdiff=int(np.abs(rgb.astype(int) - rgb_o.astype(int)).max()),
                         depth_maxdiff=float(np.abs(d - d_o).max())))
    out = dict(n=len(rows), rgb_identical=int(sum(r["rgb_equal"] for r in rows)),
               depth_maxdiff=max(r["depth_maxdiff"] for r in rows), rgb_maxdiff=max(r["rgb_maxdiff"] for r in rows))
    print(json.dumps(out))
    json.dump(dict(summary=out, rows=rows), open("results/figures/part3/structfocal/e7/e7_verify.json", "w"), indent=1)


if __name__ == "__main__":
    main()
