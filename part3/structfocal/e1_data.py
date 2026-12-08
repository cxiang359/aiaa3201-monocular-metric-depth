"""Loaders for the E1 v2 geometry check (e1_planes.py): each clip yields metric camera-frame points per frame.

Every loader returns dict(name, kind, f (fx), fy, frames=generator of [N,3] arrays). Data roots under ~/p3_data.
  arkit   ARKitScenes upsampling (Validation): iPad, depth rendered from a Faro laser-scan mesh, 1920x1440,
          per-frame intrinsics from raw/<vid>/wide_intrinsics (*.pincam: w h fx fy cx cy). png in mm.
  tum     TUM RGB-D (Kinect v1), png / 5000; fr3 depth registered to RGB.
  bonn    Bonn RGB-D Dynamic (Asus Xtion), via part3/focal_gap/gap_data.py.
  eth3d   ETH3D high-res multi-view training, undistorted DSLR (PINHOLE in cameras.txt), depth from a laser scan,
          raw float32 6048x4032 per image (0 / inf = no data).
  kitti   KITTI raw, Velodyne points in the rectified cam-2 frame (P_rect_02), sparse.
  sintel  MPI Sintel training depth (.dpt) + camdata_left (.cam), synthetic, exact geometry.
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "focal_gap"))
ROOT = os.path.expanduser("~/p3_data")


def backproject(z, fx, fy, cx, cy, stride=4, dmin=0.1, dmax=10.0):
    z = z[::stride, ::stride]
    v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]].astype(np.float64) * stride
    ok = np.isfinite(z) & (z > dmin) & (z < dmax)
    Z = z[ok].astype(np.float64)
    return np.stack([(u[ok] - cx) * Z / fx, (v[ok] - cy) * Z / fy, Z], 1)


def _even(lst, n):
    if len(lst) <= n:
        return lst
    return [lst[i] for i in np.linspace(0, len(lst) - 1, n).round().astype(int)]


# ---------------------------------------------------------------- ARKitScenes
def arkit_clips(root=f"{ROOT}/arkit", n=30, lidar=False):
    """lidar=False: laser-scan GT (highres_depth). lidar=True: the iPad's own LiDAR depth (lowres_depth, 256x192,
    confidence == 2 only) for the same frames, i.e. a consumer depth sensor on the same scenes."""
    for vid in sorted(os.listdir(root)):
        d = os.path.join(root, vid)
        files = sorted(glob.glob(f"{d}/highres_depth/*.png"))
        if not files or not os.path.isdir(f"{d}/wide_intrinsics"):
            continue
        intr = {os.path.basename(p)[:-7]: p for p in glob.glob(f"{d}/wide_intrinsics/*.pincam")}
        keys = sorted(intr, key=lambda k: float(k.split("_")[1]))
        kt = np.array([float(k.split("_")[1]) for k in keys])
        files = _even(files, n)

        def K_of(f):
            k = os.path.basename(f)[:-4]
            if k not in intr:
                k = keys[int(np.abs(kt - float(k.split("_")[1])).argmin())]
            w, h, fx, fy, cx, cy = np.loadtxt(intr[k])
            return fx, fy, cx, cy

        fx0 = float(np.median([K_of(f)[0] for f in files]))

        def gen(files=files, K_of=K_of):
            for f in files:
                fx, fy, cx, cy = K_of(f)
                if lidar:
                    z = cv2.imread(f.replace("highres_depth", "lowres_depth"), cv2.IMREAD_UNCHANGED) / 1000.0
                    conf = cv2.imread(f.replace("highres_depth", "confidence"), cv2.IMREAD_UNCHANGED)
                    z = np.where(conf == 2, z, 0.0)
                    s = z.shape[1] / 1920.0  # wide intrinsics are for 1920x1440
                    fx, fy, cx, cy = fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5
                    P = backproject(z, fx, fy, cx, cy, stride=1, dmax=8.0)
                else:
                    z = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000.0
                    P = backproject(z, fx, fy, cx, cy, stride=6, dmax=8.0)
                yield P * np.array([1, fy / fx, 1])  # square pixels at fx (fy folded in)

        if lidar:
            yield dict(name=f"arkitlidar_{vid}", kind="iPad LiDAR (consumer ToF)", f=fx0 * 256 / 1920, frames=gen())
        else:
            yield dict(name=f"arkit_{vid}", kind="iPad + laser-scan mesh", f=fx0, frames=gen())


# ---------------------------------------------------------------- TUM / Bonn
K_TUM = {"freiburg1": (517.3, 516.5, 318.6, 255.3), "freiburg2": (520.9, 521.0, 325.1, 249.7),
         "freiburg3": (535.4, 539.2, 320.1, 247.6)}


def tum_clips(root=f"{ROOT}/tum", n=30, K_override=None):
    for d in sorted(glob.glob(f"{root}/rgbd_dataset_*")):
        if not os.path.isdir(d):
            continue
        fr = [k for k in K_TUM if k in d][0]
        fx, fy, cx, cy = K_override or K_TUM[fr]
        files = _even(sorted(glob.glob(f"{d}/depth/*.png")), n)

        def gen(files=files, K=(fx, fy, cx, cy)):
            for f in files:
                z = cv2.imread(f, cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
                P = backproject(z, *K, stride=3, dmin=0.3, dmax=5.0)
                yield P * np.array([1, K[1] / K[0], 1])

        yield dict(name="tum_" + os.path.basename(d).replace("rgbd_dataset_", ""), kind="Kinect v1", f=fx,
                   frames=gen())


def bonn_clips(root=f"{ROOT}/bonn", seqs=("balloon2", "crowd2", "person_tracking2"), n=110, step=4):
    from gap_data import bonn
    for s in seqs:
        c = bonn(root, s, n=n)
        fx, fy, cx, cy = c["K"][0, 0], c["K"][1, 1], c["K"][0, 2], c["K"][1, 2]

        def gen(c=c, K=(fx, fy, cx, cy)):
            for z in c["depth"][::step]:
                P = backproject(z, *K, stride=3, dmin=0.3, dmax=5.0)
                yield P * np.array([1, K[1] / K[0], 1])

        yield dict(name=c["name"], kind="Asus Xtion", f=float(fx), frames=gen())


# ---------------------------------------------------------------- ETH3D
def _tpf_distort(u, v, k1, k2, p1, p2, k3, k4, sx1, sy1):
    """COLMAP THIN_PRISM_FISHEYE distortion offsets on fisheye-normalized coords."""
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    radial = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
    return (u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2) + sx1 * r2,
            v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2) + sy1 * r2)


def _tpf_rays(W, H, prm, stride):
    """Unit-z rays (x, y, 1) of the distorted pixels on a strided grid (fixed-point inversion of the model)."""
    fx, fy, cx, cy = prm[:4]
    v, u = np.mgrid[0:H:stride, 0:W:stride].astype(np.float64)
    ud, vd = (u - cx) / fx, (v - cy) / fy
    uf, vf = ud.copy(), vd.copy()
    for _ in range(50):
        du, dv = _tpf_distort(uf, vf, *prm[4:])
        uf, vf = ud - du, vd - dv
    th = np.sqrt(uf ** 2 + vf ** 2)
    s = np.where(th > 1e-12, np.tan(th) / np.maximum(th, 1e-12), 1.0)
    return uf * s, vf * s


def eth3d_clips(root=f"{ROOT}/eth3d", n=40, stride=12):
    """GT depth maps belong to the original (distorted) 6048x4032 images, so pixels are back-projected through the
    THIN_PRISM_FISHEYE model of dslr_calibration_jpg; depth is taken as z in the camera frame. The returned f is the
    focal of the undistorted pinhole camera (same fx as the distorted model's)."""
    for d in sorted(glob.glob(f"{root}/*")):
        cams = f"{d}/dslr_calibration_jpg/cameras.txt"
        imgs = f"{d}/dslr_calibration_jpg/images.txt"
        if not (os.path.exists(cams) and os.path.exists(imgs)):
            continue
        K = {}
        for l in open(cams):
            if l.startswith("#") or not l.strip():
                continue
            p = l.split()
            K[p[0]] = (int(p[2]), int(p[3]), np.array([float(x) for x in p[4:]]))
        im = []
        lines = [l for l in open(imgs) if not l.startswith("#")]
        for l in lines[::2]:
            p = l.split()
            if len(p) >= 10:
                im.append((p[9], p[8]))
        im = _even(sorted(im), n)
        fx0 = float(np.median([K[c][2][0] for _, c in im]))
        rays = {c: _tpf_rays(W, H, prm, stride) for c, (W, H, prm) in K.items()}

        def gen(im=im, K=K, d=d, rays=rays):
            for name, c in im:
                W, H, prm = K[c]
                path = os.path.join(d, "ground_truth_depth", name)
                if not os.path.exists(path):
                    continue
                z = np.fromfile(path, dtype=np.float32).reshape(H, W)[::stride, ::stride].astype(np.float64)
                x, y = rays[c]
                ok = np.isfinite(z) & (z > 0.1) & (z < 60)
                P = np.stack([x[ok] * z[ok], y[ok] * z[ok], z[ok]], 1)
                yield P * np.array([1, prm[1] / prm[0], 1])

        yield dict(name="eth3d_" + os.path.basename(d), kind="DSLR + laser scan", f=fx0, frames=gen())


# ---------------------------------------------------------------- KITTI
def _read_calib(path):
    out = {}
    for l in open(path):
        if ":" in l:
            k, v = l.split(":", 1)
            try:
                out[k] = np.array([float(x) for x in v.split()])
            except ValueError:
                pass
    return out


def kitti_clips(root=f"{ROOT}/kitti", n=40):
    for date in sorted(glob.glob(f"{root}/20*_*_*")):
        cc = _read_calib(f"{date}/calib_cam_to_cam.txt")
        vc = _read_calib(f"{date}/calib_velo_to_cam.txt")
        P2 = cc["P_rect_02"].reshape(3, 4)
        R0 = np.eye(4)
        R0[:3, :3] = cc["R_rect_00"].reshape(3, 3)
        Tv = np.eye(4)
        Tv[:3, :3], Tv[:3, 3] = vc["R"].reshape(3, 3), vc["T"]
        W, H = cc["S_rect_02"].astype(int)
        for drive in sorted(glob.glob(f"{date}/*_sync")):
            files = _even(sorted(glob.glob(f"{drive}/velodyne_points/data/*.bin")), n)

            def gen(files=files, P2=P2, R0=R0, Tv=Tv, W=W, H=H):
                for f in files:
                    x = np.fromfile(f, dtype=np.float32).reshape(-1, 4)[:, :3]
                    X = R0 @ Tv @ np.c_[x, np.ones(len(x))].T  # rectified cam-0 frame
                    uvw = P2 @ X
                    z = uvw[2]
                    ok = z > 1.0
                    u, v = uvw[0, ok] / z[ok], uvw[1, ok] / z[ok]
                    ok2 = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z[ok] < 60)
                    # points in the rectified cam-2 frame: X2 = X0 + baseline shift (P2[0,3] / fx along x)
                    Xc = X[:3, ok][:, ok2].T.copy()
                    Xc[:, 0] += P2[0, 3] / P2[0, 0]
                    yield Xc

            yield dict(name="kitti_" + os.path.basename(drive).replace("_sync", ""), kind="car + Velodyne",
                       f=float(P2[0, 0]), frames=gen())


# ---------------------------------------------------------------- Sintel
def _dpt(path):
    with open(path, "rb") as fh:
        np.fromfile(fh, np.float32, 1)
        w, h = np.fromfile(fh, np.int32, 2)
        return np.fromfile(fh, np.float32, w * h).reshape(h, w)


def _cam(path):
    with open(path, "rb") as fh:
        np.fromfile(fh, np.float32, 1)
        return np.fromfile(fh, np.float64, 9).reshape(3, 3)


def sintel_clips(root=f"{ROOT}/sintel_depth/training", n=30):
    for d in sorted(glob.glob(f"{root}/depth/*")):
        s = os.path.basename(d)
        files = _even(sorted(glob.glob(f"{d}/*.dpt")), n)
        K0 = _cam(f"{root}/camdata_left/{s}/{os.path.basename(files[0])[:-4]}.cam")

        def gen(files=files, s=s):
            for f in files:
                K = _cam(f"{root}/camdata_left/{s}/{os.path.basename(f)[:-4]}.cam")
                z = _dpt(f)
                P = backproject(z, K[0, 0], K[1, 1], K[0, 2], K[1, 2], stride=2, dmax=60.0)
                yield P * np.array([1, K[1, 1] / K[0, 0], 1])

        yield dict(name="sintel_" + s, kind="synthetic (Blender)", f=float(K0[0, 0]), frames=gen())


LOADERS = dict(arkit=arkit_clips, arkit_lidar=lambda: arkit_clips(lidar=True), tum=tum_clips, bonn=bonn_clips, eth3d=eth3d_clips, kitti=kitti_clips,
               sintel=sintel_clips)
