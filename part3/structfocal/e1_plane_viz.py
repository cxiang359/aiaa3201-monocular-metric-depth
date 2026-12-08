"""Visualize the RANSAC planes of e1_plane_diag.py on Bonn RGB frames, with their pairwise angles at the GT focal."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {}
exec(open(os.path.join(HERE, "e1_plane_diag.py")).read().split("def unit")[0], ns)
ransac_planes, bonn = ns["ransac_planes"], ns["bonn"]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cols = np.array([[1, 0, 0], [0, 0.8, 0], [0, 0.3, 1], [1, 0.8, 0], [1, 0, 1]])
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for c_i, name in enumerate(["balloon2", "crowd2", "person_tracking2"]):
    c = bonn(os.path.expanduser("~/p3_data/bonn"), name, n=110)
    H, W = c["depth"].shape[1:]; cx, cy = (W - 1) / 2, (H - 1) / 2; f = c["K"][0, 0]
    for r, t in enumerate([0, 60]):
        z = c["depth"][t][::3, ::3]; v, u = np.mgrid[0:H:3, 0:W:3]; ok = (z > 0.3) & (z < 5)
        Q = np.stack([(u - cx) * z, (v - cy) * z, z], -1)[ok]; P = Q.copy(); P[:, :2] /= f
        ns["rng"] = np.random.default_rng(0)
        # re-run RANSAC but keep inlier masks
        idx = np.arange(len(P)); lab = -np.ones(len(P), int); ms = []
        for k in range(5):
            if len(idx) < 500: break
            best = None
            for _ in range(400):
                s = ns["rng"].choice(idx, 3, replace=False); n = np.cross(P[s[1]] - P[s[0]], P[s[2]] - P[s[0]])
                if np.linalg.norm(n) < 1e-9: continue
                n /= np.linalg.norm(n); inl = np.abs((P[idx] - P[s[0]]) @ n) < 0.01 * np.maximum(P[idx, 2], 1)
                if best is None or inl.sum() > best.sum(): best = inl
            if best.sum() < 0.04 * len(P): break
            sel = idx[best]; lab[sel] = k
            ms.append(np.linalg.lstsq(Q[sel], np.ones(len(sel)), rcond=None)[0]); idx = idx[~best]
        img = c["frames"][t][::3, ::3].astype(float) / 255
        L = -np.ones(z.shape, int); L[ok] = lab
        over = img.copy()
        for k in range(len(ms)):
            over[L == k] = 0.45 * img[L == k] + 0.55 * cols[k]
        ax = axes[r, c_i]; ax.imshow(over); ax.axis("off")
        txt = []
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                ni = np.array([ms[i][0], ms[i][1], ms[i][2] / f]); nj = np.array([ms[j][0], ms[j][1], ms[j][2] / f])
                a = np.degrees(np.arccos(abs(ni @ nj) / np.linalg.norm(ni) / np.linalg.norm(nj)))
                if a > 60: txt.append(f"{'RGBYM'[i]}-{'RGBYM'[j]} {a:.1f}°")
        ax.set_title(f"{name} t={t}: " + ", ".join(txt), fontsize=8)
fig.tight_layout(); fig.savefig("results/figures/part3/structfocal/e1/plane_viz.png", dpi=100)
