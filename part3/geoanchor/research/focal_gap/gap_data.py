"""Clips with metric GT depth and GT intrinsics, for the focal-gap experiment (part3/focal-gap.md).

Each loader returns dict(frames=uint8 [N,H,W,3] RGB, depth=float32 [N,H,W] meters (0 = invalid),
K=float64 [3,3] GT intrinsics in the frame's pixel grid, name=str, dmax=float).

Bonn RGB-D Dynamic: official calibration (https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset),
fx 542.822841, fy 542.576870, cx 315.593520, cy 237.756098; depth registered to RGB, png / 5000.
TUM RGB-D freiburg1: fx 517.3, fy 516.5, cx 318.6, cy 255.3 (TUM file_formats page); png / 5000.
Frames 30..30+N for Bonn follow the DepthCrafter evaluation.
"""
import os

import cv2
import numpy as np

K_BONN = np.array([[542.822841, 0, 315.593520], [0, 542.576870, 237.756098], [0, 0, 1]])
K_TUM_FR1 = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])


def _read_list(path):
    out = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        out.append(line.split())
    return out


def _associate(rgb, depth, tol=0.02):
    dt = np.array([float(r[0]) for r in depth])
    pairs = []
    for r in rgb:
        i = int(np.argmin(np.abs(dt - float(r[0]))))
        if abs(dt[i] - float(r[0])) < tol:
            pairs.append((r[1], depth[i][1]))
    return pairs


def load_tum_format(seq_dir, K, start, n, name, dmax=10.0):
    pairs = _associate(_read_list(os.path.join(seq_dir, "rgb.txt")), _read_list(os.path.join(seq_dir, "depth.txt")))
    pairs = pairs[start:start + n]
    frames = np.stack([cv2.cvtColor(cv2.imread(os.path.join(seq_dir, p[0])), cv2.COLOR_BGR2RGB) for p in pairs])
    depth = np.stack([cv2.imread(os.path.join(seq_dir, p[1]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
                      for p in pairs])
    return dict(frames=frames, depth=depth, K=K.astype(np.float64), name=name, dmax=dmax)


def bonn(root, seq, start=30, n=110):
    return load_tum_format(os.path.join(root, f"rgbd_bonn_{seq}"), K_BONN, start, n, f"bonn_{seq}")


def tum_fr1(root, seq, start=0, n=110):
    return load_tum_format(os.path.join(root, f"rgbd_dataset_freiburg1_{seq}"), K_TUM_FR1, start, n, f"tum_fr1_{seq}")
