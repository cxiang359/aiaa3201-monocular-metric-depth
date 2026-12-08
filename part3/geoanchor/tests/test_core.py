"""Structural guarantees of GeoAnchor (code plan 4.4 / 4.6). Run: python -m pytest part3/geoanchor/tests -q"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geo import _legacy  # noqa: E402,F401
from geoanchor.fallback import apply  # noqa: E402
from geoanchor.features import DC, DF  # noqa: E402
from geoanchor.lsq import solve_lsq  # noqa: E402
from geoanchor.models import GeoAnchorV  # noqa: E402
from data.zoom import center_crop_box, transform_K  # noqa: E402


def test_lsq_no_edges_is_prior():
    a, w = torch.randn(3, 5, dtype=torch.float64), torch.rand(3, 5, dtype=torch.float64) + 0.1
    x, var = solve_lsq(a, w, torch.zeros(3, 0, 2, dtype=torch.long), torch.zeros(3, 0), torch.zeros(3, 0), eps=0)
    assert torch.allclose(x, a) and torch.allclose(var, 1 / w)


def test_lsq_matches_zoomanchor():
    import e6_zoomanchor
    rng = np.random.default_rng(0)
    T = 6
    edges = {(i, j): float(rng.normal()) for i in range(T) for j in range(i + 1, T) if rng.random() < 0.7}
    edges[(0, 1)] = 0.3
    ref = e6_zoomanchor.solve(list(range(T)), edges)  # first node of the component fixed to 0
    E = torch.tensor([list(k) for k in edges])[None]
    l = torch.tensor(list(edges.values()), dtype=torch.float64)[None]
    w = torch.full((1, T), 1e-12, dtype=torch.float64)
    w[0, 0] = 1e9
    x, _ = solve_lsq(torch.zeros(1, T, dtype=torch.float64), w, E, l, torch.ones_like(l), eps=0)
    assert np.allclose(x[0].numpy(), [ref[t][0] for t in range(T)], atol=1e-6)


def test_lsq_gradcheck_and_variance():
    a = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    w = (torch.rand(2, 4, dtype=torch.float64) + 0.1).requires_grad_()
    E = torch.tensor([[[0, 1], [1, 2], [2, 3]]] * 2)
    l = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    we = (torch.rand(2, 3, dtype=torch.float64) + 0.1).requires_grad_()
    assert torch.autograd.gradcheck(lambda *t: solve_lsq(t[0], t[1], E, t[2], t[3])[0], (a, w, l, we))
    x, var = solve_lsq(a, w, E, l, we, eps=0)
    A = torch.diag_embed(w)
    for b in range(2):
        for k, (i, j) in enumerate(E[b].tolist()):
            for p, q, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                A[b, p, q] = A[b, p, q] + s * we[b, k]
    assert torch.allclose(var, torch.diagonal(torch.linalg.inv(A), dim1=-2, dim2=-1))


def test_lsq_padding_does_not_change_solution():
    a, w = torch.randn(1, 3, dtype=torch.float64), torch.rand(1, 3, dtype=torch.float64) + 0.1
    E, l, we = torch.tensor([[[0, 1], [1, 2]]]), torch.randn(1, 2, dtype=torch.float64), torch.ones(1, 2, dtype=torch.float64)
    x, _ = solve_lsq(a, w, E, l, we, eps=0)
    ap, wp = torch.cat([a, torch.randn(1, 2, dtype=torch.float64)], 1), torch.cat([w, torch.ones(1, 2, dtype=torch.float64)], 1)
    Ep = torch.cat([E, torch.tensor([[[3, 4]]])], 1)
    lp, wep = torch.cat([l, torch.ones(1, 1, dtype=torch.float64)], 1), torch.cat([we, torch.ones(1, 1, dtype=torch.float64)], 1)
    fm = torch.tensor([[True, True, True, False, False]])
    em = torch.tensor([[True, True, False]])
    xp, _ = solve_lsq(ap, wp, Ep, lp, wep, fm, em, eps=0)
    assert torch.allclose(xp[0, :3], x[0])


def test_zero_init_is_depth_pro_2():
    torch.manual_seed(0)
    m = GeoAnchorV(DF, DC).eval()
    B, T = 7, 5
    xf, xc, e = torch.randn(B, T, DF), torch.randn(B, DC), torch.randn(B, T, 248)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 2:] = False
    anchors = torch.randn(B, 4)
    delta, sigma, _ = m(xf, mask, xc, e, anchors)
    assert torch.all(delta == 0)
    calib = dict(single=dict(kappa=0.0, sigma_max=math.inf), video=dict(kappa=0.0, sigma_max=math.inf))
    f0 = 1234.5678
    f, adopted = apply(f0, float(delta[0]), float(sigma[0]), T, calib)
    assert f is f0 and not adopted  # |delta| > 0 * sigma is False at delta == 0: Depth Pro 2's own float


def test_struct_init_starts_at_structfocal():
    m = GeoAnchorV(DF, DC, init="struct").eval()
    anchors = torch.tensor([[0.2, 0.1, 1.0, 1.0], [0.2, 0.1, 0.0, 1.0]])
    d, _, _ = m(torch.zeros(2, 3, DF), torch.ones(2, 3, dtype=torch.bool), torch.zeros(2, DC), torch.zeros(2, 3, 248), anchors)
    assert torch.allclose(d, torch.tensor([0.2, 0.0]))


def test_mode_v_one_focal_per_clip():
    """Mode V returns one Delta per clip, so every frame is scaled by the same constant (temporal metrics of
    Depth Pro 2 are unchanged after per-clip alignment)."""
    m = GeoAnchorV(DF, DC)
    d, s, _ = m(torch.randn(3, 8, DF), torch.ones(3, 8, dtype=torch.bool), torch.randn(3, DC), torch.randn(3, 8, 248),
                torch.randn(3, 4))
    assert d.shape == (3,) and s.shape == (3,)


def test_zoom_intrinsics_reproject():
    rng = np.random.default_rng(0)
    W, H, K = 1920, 1440, [1500.0, 1500.0, 959.5, 719.5]
    P = rng.uniform([-2, -1.5, 2], [2, 1.5, 6], (200, 3))
    uv = lambda K, P: np.stack([K[0] * P[:, 0] / P[:, 2] + K[2], K[1] * P[:, 1] / P[:, 2] + K[3]], 1)  # noqa: E731
    p = uv(K, P)
    for z in (1.0, 1.5, 2.0, 2.7):
        box = center_crop_box(W, H, z)
        x0, y0, w, h = box
        assert np.allclose(uv(transform_K(K, box, "none", (W, H)), P), p - [x0, y0])
        q = (p - [x0, y0] + 0.5) * [W / w, H / h] - 0.5
        assert np.allclose(uv(transform_K(K, box, "bilinear", (W, H)), P), q)


def test_evidence_bound():
    """Stage 1b: the correction stays in [min(0, b*ev), max(0, b*ev)]; no evidence -> 0."""
    torch.manual_seed(0)
    m = GeoAnchorV(DF, DC, bound=1.5)
    with torch.no_grad():
        m.head.bias[2] = 5.0  # c = +5: a huge unbounded push up
    anchors = torch.tensor([[0.2, 0.0, 1.0, 0.0],    # struct +0.2 -> at most +0.3
                            [-0.1, 0.0, 1.0, 0.0],   # struct -0.1 -> cannot go up at all
                            [0.0, 0.0, 0.0, 0.0]])   # no evidence -> 0
    d, _, _ = m.eval()(torch.zeros(3, 2, DF), torch.ones(3, 2, dtype=torch.bool), torch.zeros(3, DC),
                       torch.zeros(3, 2, 248), anchors)
    assert torch.allclose(d, torch.tensor([0.3, 0.0, 0.0]))


def test_short_regime():
    from geoanchor.fallback import regime
    c3 = dict(single={}, short={}, video={})
    c2 = dict(single={}, video={})
    assert [regime(t, c3) for t in (1, 2, 3, 4)] == ["single", "short", "short", "video"]
    assert [regime(t, c2) for t in (1, 2, 3, 4)] == ["single", "video", "video", "video"]
