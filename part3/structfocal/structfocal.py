"""StructFocal core: estimate a video's focal length from right angles in its depth maps (part3/structfocal-plan.md).

Geometry. Write a depth map as q = ((u-cx) d, (v-cy) d, d) per pixel, where d is any per-pixel quantity that is
proportional to depth and does not depend on the focal length:
  - GT depth with a candidate f: P(f) = ((u-cx) Z/f, (v-cy) Z/f, Z) = (1/f) diag(1,1,f) q  with d = Z;
  - Depth Pro 2: depth = f / (W inv), so P(f) = diag(1,1,f) q  with d = 1 / (W inv).
Either way P(f) is q stretched along the optical axis by f (up to a global scale, which does not change angles).
A plane with normal m in q-space has normal n(f) ~ (m1, m2, m3 / f) in 3D, so two planes are orthogonal iff
    f^2 = - m3 m3' / (m1 m1' + m2 m2')                                                         (closed form)
Planes whose normal is along the optical axis (alpha = 0) or perpendicular to it (alpha = 90 deg) do not change
under the stretch and carry no information; alpha ~ 45 deg is best. Weight w = |sin 2a1 sin 2a2| sqrt(area1 area2).

Per frame: q-space normals -> clusters of dominant directions (at the initial focal f0) -> closed-form f for every
near-orthogonal cluster pair -> votes (log f, w). Per video: weighted kernel density over log f, take the mode.
No training; the only input is a depth-like map and an initial focal f0 (used only to pick and weight pairs).
"""
import numpy as np


def _box(x, r):
    """Mean filter of half-width r via integral image (NaN-free input)."""
    k = 2 * r + 1
    p = np.pad(x, ((r + 1, r), (r + 1, r)), mode="edge").cumsum(0).cumsum(1)
    return (p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]) / (k * k)


def qspace_normals(d, valid, cx, cy, stride=4, smooth=3, step=2, max_rel_jump=0.3):
    """Per-pixel q-space normals m (unnormalized orientation) on a strided grid.

    d: [H,W] depth-like map; valid: [H,W] bool. Returns m [h,w,3], ok [h,w] bool.
    """
    H, W = d.shape
    vf = valid.astype(np.float64)
    dz = np.where(valid, d, 0.0).astype(np.float64)
    # smooth d over valid pixels only (normalized convolution), then sample on a strided grid
    num, den = _box(dz, smooth * stride // 2 + 1), _box(vf, smooth * stride // 2 + 1)
    ds = np.where(den > 0.5, num / np.maximum(den, 1e-9), 0.0)[::stride, ::stride]
    ok = (den > 0.9)[::stride, ::stride] & valid[::stride, ::stride]
    v, u = np.mgrid[0:H:stride, 0:W:stride].astype(np.float64)
    q = np.stack([(u - cx) * ds, (v - cy) * ds, ds], -1)
    # central differences over +-step grid cells
    du = np.zeros_like(q)
    dv = np.zeros_like(q)
    du[:, step:-step] = q[:, 2 * step:] - q[:, :-2 * step]
    dv[step:-step] = q[2 * step:] - q[:-2 * step]
    m = np.cross(du, dv)
    okk = ok.copy()
    okk[:, :step] = okk[:, -step:] = False
    okk[:step] = okk[-step:] = False
    # reject depth discontinuities: relative change of d across the stencil (grazing planes stay below this)
    jump = np.zeros_like(ds)
    jump[:, step:-step] = np.abs(ds[:, 2 * step:] - ds[:, :-2 * step])
    jump[step:-step] = np.maximum(jump[step:-step], np.abs(ds[2 * step:] - ds[:-2 * step]))
    okk &= jump < max_rel_jump * np.maximum(ds, 1e-9)
    okk[step:-step] &= ok[2 * step:] & ok[:-2 * step]
    okk[:, step:-step] &= ok[:, 2 * step:] & ok[:, :-2 * step]
    okk &= np.linalg.norm(m, axis=-1) > 0
    return m, okk


def to_unit(m, f):
    n = np.stack([m[..., 0], m[..., 1], m[..., 2] / f], -1)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return n


def dominant_directions(n, k=8, min_frac=0.03, max_spread_deg=12.0, merge_deg=12.0, iters=20, seed=0):
    """Antipodal spherical k-means on unit normals [N,3]. Returns list of (mean_dir, frac)."""
    N = len(n)
    if N < 200:
        return []
    rng = np.random.default_rng(seed)
    c = n[rng.choice(N, k, replace=False)]
    for _ in range(iters):
        s = n @ c.T
        lab = np.abs(s).argmax(1)
        sg = np.sign(s[np.arange(N), lab])[:, None]
        for j in range(k):
            sel = lab == j
            if sel.sum() == 0:
                c[j] = n[rng.integers(N)]
                continue
            v = (n[sel] * sg[sel]).sum(0)
            c[j] = v / max(np.linalg.norm(v), 1e-12)
    s = np.abs(n @ c.T)
    lab = s.argmax(1)
    out = []
    for j in range(k):
        sel = lab == j
        frac = sel.mean()
        if frac < min_frac:
            continue
        ang = np.degrees(np.arccos(np.clip(s[sel, j], -1, 1)))
        # tight core only: re-estimate from normals within the spread limit
        core = ang < max_spread_deg
        if core.sum() < 0.5 * sel.sum() or core.mean() * frac < min_frac * 0.5:
            continue
        sub = n[sel][core]
        sg2 = np.sign(sub @ c[j])[:, None]
        v = (sub * sg2).sum(0)
        out.append((v / np.linalg.norm(v), float(core.sum()) / N))
    # merge near-duplicates (keep larger)
    out.sort(key=lambda t: -t[1])
    merged = []
    for d_, fr in out:
        if all(abs(d_ @ e) < np.cos(np.radians(merge_deg)) for e, _ in merged):
            merged.append((d_, fr))
    return merged


def frame_votes(d, valid, f0, cx, cy, ortho_win=30.0, min_sens=20.0, fmin_ratio=0.5, fmax_ratio=2.0, **kw):
    """Closed-form focal votes from one frame. Returns list of dict(f, w, a1, a2)."""
    m, ok = qspace_normals(d, valid, cx, cy, **{k: v for k, v in kw.items() if k in ("stride", "smooth", "step")})
    if ok.sum() < 200:
        return []
    mm = m[ok]
    n0 = to_unit(mm, f0)
    dirs = dominant_directions(n0)
    votes = []
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            (ni, ai), (nj, aj) = dirs[i], dirs[j]
            ang = np.degrees(np.arccos(np.clip(abs(ni @ nj), 0, 1)))
            if ang < 90 - ortho_win:  # |cos| >= cos(60): not near-orthogonal
                continue
            # back to q-space normals: m ~ (n1, n2, n3 f0)
            mi = np.array([ni[0], ni[1], ni[2] * f0])
            mj = np.array([nj[0], nj[1], nj[2] * f0])
            den = mi[0] * mj[0] + mi[1] * mj[1]
            num = -mi[2] * mj[2]
            if den == 0 or num / den <= 0:
                continue
            f = float(np.sqrt(num / den))
            if not (fmin_ratio * f0 <= f <= fmax_ratio * f0):
                continue
            # observability at the voted focal (alpha = angle between normal and optical axis)
            ui, uj = to_unit(mi, f), to_unit(mj, f)
            a1, a2 = np.arccos(min(abs(ui[2]), 1.0)), np.arccos(min(abs(uj[2]), 1.0))
            # sensitivity: how many degrees the pair angle moves per unit log f (finite difference);
            # with angle noise sigma, the log-f error is sigma / sens, so weight = sens^2 (inverse variance)
            e = 0.01
            th = [np.degrees(np.arccos(np.clip(to_unit(mi, f * s) @ to_unit(mj, f * s), -1, 1))) for s in
                  (np.exp(-e), np.exp(e))]
            sens = abs(th[1] - th[0]) / (2 * e)  # deg per unit log f
            if sens < min_sens:
                continue
            w = sens ** 2 * np.sqrt(ai * aj) / 1e4
            votes.append(dict(f=f, w=float(w), sens=float(sens), a1=float(np.degrees(a1)), a2=float(np.degrees(a2)),
                              frac=(ai, aj), angle_f0=float(ang)))
    return votes


def _procrustes(A, B):
    """Rotation R minimizing |R A - B| for column-stacked directions (3xN)."""
    U, _, Vt = np.linalg.svd(B @ A.T)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def mf_cost_curve(m, fgrid, tau_deg=12.0, iters=8, R0=None):
    """Manhattan-frame fit of all q-space normals m [N,3] for every focal in fgrid (Straub-style).

    For each f: unit normals n(f), fit a rotation R so that each normal is close to one of the 6 axes +-R e_k,
    cost = mean truncated squared angle to the nearest axis (deg^2). Returns cost [len(fgrid)], inlier share.
    Warm-started along the grid; frames whose normals do not change with f give flat curves (no information).
    """
    tau = np.radians(tau_deg)
    costs, inl = [], []
    R = np.eye(3) if R0 is None else R0
    for f in fgrid:
        n = to_unit(m, f)
        for _ in range(iters):
            c = n @ R  # cosines with the 3 axes
            k = np.abs(c).argmax(1)
            ck = c[np.arange(len(n)), k]
            ang = np.arccos(np.clip(np.abs(ck), -1, 1))
            sel = ang < tau
            if sel.sum() < 10:
                break
            tgt = np.zeros((sel.sum(), 3))
            tgt[np.arange(sel.sum()), k[sel]] = np.sign(ck[sel])
            # find R with R tgt ~ n  (axes rotated onto the normals)
            R = _procrustes(tgt.T, n[sel].T)
        c = n @ R
        ang = np.arccos(np.clip(np.abs(c).max(1), -1, 1))
        costs.append(float(np.mean(np.minimum(ang, tau) ** 2)) * (180 / np.pi) ** 2)
        inl.append(float((ang < tau).mean()))
    return np.array(costs), np.array(inl), R


def mf_init(m, f0):
    """Initial Manhattan frame from the dominant directions at f0 (Gram-Schmidt of the two largest near-orthogonal)."""
    dirs = dominant_directions(to_unit(m, f0))
    if len(dirs) < 2:
        return None
    a = dirs[0][0]
    for d_, _ in dirs[1:]:
        if abs(a @ d_) < np.cos(np.radians(60)):
            b = d_ - (d_ @ a) * a
            b /= np.linalg.norm(b)
            return np.stack([a, b, np.cross(a, b)], 1)
    return None


def aggregate(votes, f0, bw=0.03, span=0.7, ngrid=1401):
    """Weighted KDE over log f; returns (f_mode, info)."""
    if not votes:
        return None, dict(n_votes=0, w_sum=0.0)
    lf = np.log([v["f"] for v in votes])
    w = np.array([v["w"] for v in votes])
    g = np.linspace(np.log(f0) - span, np.log(f0) + span, ngrid)
    dens = (w[None] * np.exp(-0.5 * ((g[:, None] - lf[None]) / bw) ** 2)).sum(1)
    i = int(dens.argmax())
    # peak width: half-max interval
    hm = dens[i] / 2
    lo = i
    while lo > 0 and dens[lo] > hm:
        lo -= 1
    hi = i
    while hi < ngrid - 1 and dens[hi] > hm:
        hi += 1
    # share of weight within +-5% of the mode
    share = float(w[np.abs(lf - g[i]) < np.log(1.05)].sum() / w.sum())
    return float(np.exp(g[i])), dict(n_votes=len(votes), w_sum=float(w.sum()),
                                     fwhm_pct=float((np.exp(g[hi] - g[lo]) - 1) * 100), share_5pct=share,
                                     grid=g, dens=dens)


def weighted_median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])
