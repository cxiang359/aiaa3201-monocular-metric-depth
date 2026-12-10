"""Compare planar geometry under optical-axis Z vs Euclidean ray length."""
import argparse
from pathlib import Path

import numpy as np

# Official diode-devkit intrinsics.txt for 1024x768 computational crops.
FX, FY, CX, CY = 886.81, 927.06, 512., 384.


def check(depth, mask, bounds):
    if depth.shape != (768, 1024) or mask.shape != depth.shape:
        raise ValueError("official RGB crop/mask geometry required")
    x0, y0, x1, y1 = bounds
    y, x = np.mgrid[y0:y1,x0:x1]
    d = depth[y,x]
    v = (mask[y,x]==1) & np.isfinite(d) & (d>0)
    u, t = (x[v]-CX)/FX, (y[v]-CY)/FY
    design = np.column_stack((np.ones(len(u)), u, t))
    d = d[v]
    train = (x[v]//12+y[v]//12) % 2 == 0
    if min(int(train.sum()),int((~train).sum())) < 300:
        raise ValueError("too few valid pixels")
    euclidean_per_z = np.sqrt(1+u*u+t*t)
    result = {}
    for name, inverse in (("stored_axial", 1./d), ("stored_radial", euclidean_per_z/d)):
        fit = np.linalg.lstsq(design[train],inverse[train],rcond=None)[0]
        pred = design[~train] @ fit
        err = np.abs(pred/inverse[~train]-1.)
        result[name] = np.quantile(err,[.5,.95]).tolist()
    return len(d),result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("depth", type=Path)
    a.add_argument("mask", type=Path)
    a.add_argument("bounds", nargs=4, type=int)
    p = a.parse_args()
    z = np.load(p.depth,allow_pickle=False).squeeze()
    m = np.load(p.mask,allow_pickle=False).squeeze()
    print(check(z,m,p.bounds))
