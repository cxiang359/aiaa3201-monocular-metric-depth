"""Mode Z structural tests (plan section 13.2). Run on the server env: python -m pytest or the plain runner."""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geo import _legacy  # noqa: E402,F401
from data.make_zoom_manifest import zoom_path  # noqa: E402
from geoanchor.graph_z import ModeZ, heuristic_weights, prior, solve, zoomanchor_e6  # noqa: E402
from geoanchor.losses_z import mode_z_loss  # noqa: E402

DF, DE, G = 21, 11, 7


def toy(B=3, T=5, seed=0, exact=True):
    g = torch.Generator().manual_seed(seed)
    y = torch.log(torch.tensor([600.0, 750.0, 900.0, 1100.0, 1300.0], dtype=torch.float64))[:T].repeat(B, 1) - math.log(960)
    anchors = torch.zeros(B, T, 4, dtype=torch.float64)
    anchors[..., 0] = y + (0 if exact else 0.1 * torch.randn(B, T, generator=g, dtype=torch.float64))
    anchors[..., 1] = y
    amask = torch.ones(B, T, 4, dtype=torch.bool)
    amask[..., 2:] = False
    E = [(i, j) for i in range(T) for j in range(i + 1, T)]
    ei = torch.tensor(E).repeat(B, 1, 1)
    l = torch.stack([y[:, j] - y[:, i] for i, j in E], -1)
    stats = torch.zeros(B, T, 15, dtype=torch.float64)
    es = torch.zeros(B, len(E), G, dtype=torch.float64)
    es[..., 2] = 0.8
    return dict(anchors=anchors, amask=amask, stats=stats, xf=torch.randn(B, T, DF, generator=g, dtype=torch.float64),
                fmask=torch.ones(B, T, dtype=torch.bool), edge_index=ei, edge_l=l, edge_stats=es,
                xe=torch.randn(B, len(E), DE, generator=g, dtype=torch.float64),
                emask=torch.ones(B, len(E), dtype=torch.bool), gt=y)


def cfg(anchors="A1", tf=1, eta=1.0):
    return dict(anchors=anchors, tf=tf, eta=eta, robust=None, tau=1e-3, lam_geo=1.0)


def test_exact_edges_and_anchors_recover():
    b = toy()
    c, u, e = heuristic_weights(b, cfg())
    x, _, _ = solve(b, c, u, e, 1.0)
    assert torch.allclose(x, b["gt"], atol=1e-9)


def test_no_edges_equals_prior():
    b = toy(exact=False)
    b["emask"][:] = False
    c, u, e = heuristic_weights(b, cfg())
    x, _, a = solve(b, c, u, e, 3.0)
    assert torch.allclose(x, a, atol=1e-9) and torch.allclose(a, b["anchors"][..., 0])


def test_relative_edges_fix_noisy_anchors_up_to_a_constant():
    b = toy(exact=False)
    c, u, e = heuristic_weights(b, cfg())
    x, _, _ = solve(b, c, u, e, 1e6)
    d = x - b["gt"]
    assert torch.allclose(d - d.mean(1, keepdim=True), torch.zeros_like(d), atol=1e-5)  # shape exact, offset = mean noise


def test_weight_scale_invariance():
    b = toy(exact=False)
    c, u, e = heuristic_weights(b, cfg())
    x1, v1, _ = solve(b, c, u, e, 2.0)
    x2, v2, _ = solve(b, c, 7 * u, 7 * e, 2.0)
    assert torch.allclose(x1, x2, atol=1e-5) and torch.allclose(v1, 7 * v2, rtol=1e-3)


def test_missing_anchor_is_masked_not_zero():
    b = toy()
    b["anchors"][..., 2] = 0.0  # invalid struct anchor stored as 0 must not pull the prior toward log phi = 0
    b["amask"][..., 2] = False
    a = prior(b["anchors"], torch.ones_like(b["anchors"]), b["amask"])
    assert torch.allclose(a, b["gt"])


def test_zoomanchor_e6_matches_original_rule():
    f = np.array([1000.0, 1000.0, 1000.0])  # DP2 says the same focal for all frames (shrinkage)
    edges = {(0, 1): math.log(1.5), (1, 2): math.log(1.2), (0, 2): math.log(1.8)}
    out, ad = zoomanchor_e6(f, edges, 3)
    assert ad.tolist() == [False, True, True] and np.allclose(out, [1000, 1500, 1800])
    out, ad = zoomanchor_e6(f, {(0, 1): math.log(1.1)}, 3)  # below the 1.2 gate -> untouched
    assert not ad.any() and np.allclose(out, f)


def test_learned_zero_init_equals_tf_and_bias_gated():
    b = toy(exact=False)
    for lvl in (1, 2, 3):
        m = ModeZ(DF, DE, cfg("A4", 3), level=lvl).double().eval()
        x, aux = m(b)
        c, u, e = heuristic_weights(b, cfg("A4", 3))
        xt, _, _ = solve(b, c, u, e, 1.0)
        assert torch.allclose(x, xt, atol=1e-10)
        assert (aux["bias"] is None) == (lvl < 3)


def test_gradients_flow_and_are_finite():
    b = toy(exact=False)
    m = ModeZ(DF, DE, cfg("A4", 3), level=3).double()
    m.train()
    with torch.no_grad():
        m.edge.mlp[-1].weight.normal_(0, 0.1)
        m.frame.mlp[-1].weight.normal_(0, 0.1)
    x, aux = m(b)
    loss, _ = mode_z_loss(x, b, aux, level=3)
    loss.backward()
    gs = [p.grad for p in m.parameters() if p.grad is not None]
    assert gs and all(torch.isfinite(g).all() for g in gs) and any(g.abs().sum() > 0 for g in gs)


def test_zoom_paths():
    assert np.allclose(zoom_path("linear_in", 9, 1, 2)[[0, -1]], [1, 2])
    assert np.allclose(zoom_path("zoom_out", 9, 1, 2)[[0, -1]], [2, 1])
    c = zoom_path("cycle", 9, 1, 2)
    assert np.isclose(c[0], 1) and np.isclose(c[4], 2) and np.isclose(c[-1], 1)
    assert np.allclose(zoom_path("identity", 5, 1.5, 1.5), 1.5)
    s = zoom_path("step", 9, 1, 2)
    assert set(np.round(s, 6)) == {1.0, 2.0}
