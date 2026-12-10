"""E1 check: does RANSAC plane fitting itself bias the plane angles under Kinect-like depth noise?
Synthetic Manhattan room, f = 542.8, noise sigma(Z) = 0.0012 + 0.0019 (Z - 0.4)^2 m (Khoshelham & Elberink 2012)
plus 1 mm/m depth quantization. Uses the same RANSAC + q-space LS fit as e1_plane_diag.py."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("room", os.path.join(HERE, "e1_synth_room.py"))
src = open(os.path.join(HERE, "e1_synth_room.py")).read().split("for noise in")[0]
ns = {}
exec(src, ns)
render, rot, H, W, f, cx, cy = ns["render"], ns["rot"], ns["H"], ns["W"], ns["f"], ns["cx"], ns["cy"]
src2 = open(os.path.join(HERE, "e1_plane_diag.py")).read().split("def unit")[0]
exec(src2, ns)
ransac_planes = ns["ransac_planes"]
rng = np.random.default_rng(3)
v, u = np.mgrid[0:H:3, 0:W:3]
angs, fs = [], []
for k in range(15):
    R = rot(np.radians(rng.uniform(-35, -10)), np.radians(rng.uniform(-40, 40)))
    Z = render(R, np.array([rng.uniform(-1, 1), 0, rng.uniform(-1, 1)]), 0.0)[::3, ::3]
    Z = Z + (0.0012 + 0.0019 * (Z - 0.4) ** 2) * rng.standard_normal(Z.shape)
    Z = np.round(Z / (0.001 * Z)) * (0.001 * Z)
    ok = (Z > 0.3) & (Z < 5)
    Q = np.stack([(u - cx) * Z, (v - cy) * Z, Z], -1)[ok]
    P = Q.copy(); P[:, :2] /= f
    pl = ransac_planes(Q, P)
    for i in range(len(pl)):
        for j in range(i + 1, len(pl)):
            mi, mj = pl[i][0], pl[j][0]
            ni = np.array([mi[0], mi[1], mi[2] / f]); nj = np.array([mj[0], mj[1], mj[2] / f])
            a = np.degrees(np.arccos(abs(ni @ nj) / np.linalg.norm(ni) / np.linalg.norm(nj)))
            r = -mi[2] * mj[2] / (mi[0] * mj[0] + mi[1] * mj[1])
            if a > 60 and r > 0:
                angs.append(a); fs.append(np.sqrt(r))
print(f"synthetic + Kinect noise: pairs {len(angs)}, angle median {np.median(angs):.2f} deg, f median {np.median(fs):.1f} (true {f})")
