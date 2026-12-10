"""GeoAnchor-U structural tests (UNIFIED_PLAN.md). numpy only; the E6 equivalence test needs the server env (cv2)."""
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from geoanchor import unified as U  # noqa: E402

NAN = float("nan")


def exact_edges(z):
    return {(i, j): math.log(z[j] / z[i]) for i, j in itertools.combinations(range(len(z)), 2)}


def test_pick_one_sided_gate():
    f0 = 500.0
    assert U.pick(f0, dict(struct=560.0, ft2=NAN), "struct") == (500.0, "dp2")        # 1.12 < 1.15
    assert U.pick(f0, dict(struct=580.0, ft2=NAN), "struct") == (580.0, "struct")
    assert U.pick(f0, dict(struct=400.0, ft2=300.0), "max") == (500.0, "dp2")         # smaller never adopted
    c = dict(struct=600.0, ft2=700.0)
    assert U.pick(f0, c, "struct_first") == (600.0, "struct")
    assert U.pick(f0, dict(struct=NAN, ft2=700.0), "struct_first") == (700.0, "ft2")
    assert U.pick(f0, c, "min") == (600.0, "struct")
    assert U.pick(f0, c, "max") == (700.0, "ft2")
    assert U.pick(f0, c, "ft2") == (700.0, "ft2")
    assert U.pick(f0, dict(struct=-1.0, ft2=float("inf")), "max") == (500.0, "dp2")


def test_single_is_bitwise_dp2():
    for f0 in (518.857, 1234.5678901234, 1e-3):
        assert U.single(f0) == f0
        f, info = U.zoom_sequence([f0], [2 * f0], [3 * f0], {}, "max", "all")
        assert f[0] == f0 and not info["adopted"].any()


def test_video_gate():
    assert U.video(500.0, NAN, 560.0, "ft2") == (500.0, "dp2")
    assert U.video(500.0, 590.0, 700.0, "struct_first") == (590.0, "struct")


def test_no_edges_keeps_dp2():
    f = np.array([500.0, 520.0, 480.0])
    out, info = U.zoom_sequence(f, f * 2, f * 2, {}, "max", "all")
    assert np.array_equal(out, f) and not info["adopted"].any()


def test_optical_like_recovers_trajectory():
    """True focal f z_t; DP2 accurate at the wide end, shrinks at the narrow end; FT2 collapses (much smaller)."""
    z = np.array([1.0, 1.1, 1.5, 2.2, 3.0, 4.5])
    f_true = 600 * z
    dp2 = f_true * z ** -0.25
    ft2 = f_true * 0.5
    out, info = U.zoom_sequence(dp2, np.full(6, NAN), ft2, exact_edges(z), "max", "all")  # widest anchor (M1)
    assert info["src"] == ["dp2"] and np.allclose(out, f_true, rtol=1e-9)
    out, _ = U.zoom_sequence(dp2, np.full(6, NAN), ft2, exact_edges(z), "max", "ratio")
    take = f_true / dp2 >= U.TAU
    assert np.allclose(out[take], f_true[take], rtol=1e-9) and np.array_equal(out[~take], dp2[~take])
    prop = f_true * np.exp(np.median(np.log(z[z < 1.2]) * -0.25))  # wideset: DP2 pooled over the wide frames
    out, info = U.zoom_sequence(dp2, np.full(6, NAN), ft2, exact_edges(z), "max", "all", anchor="wideset")
    assert info["src"] == ["dp2"] and np.allclose(out, prop, rtol=1e-9)
    out, info = U.zoom_sequence(dp2, np.full(6, NAN), ft2, exact_edges(z), "max", "ratio", anchor="wideset")
    take = prop / dp2 >= U.TAU
    assert take[-1] and not take[0]
    assert np.allclose(out[take], prop[take], rtol=1e-9) and np.array_equal(out[~take], dp2[~take])
    out, _ = U.zoom_sequence(dp2, np.full(6, NAN), ft2, exact_edges(z), "max", "zoom", anchor="wideset")
    mag = z >= 1.2
    assert np.allclose(out[mag], prop[mag], rtol=1e-9) and np.array_equal(out[~mag], dp2[~mag])


def test_digital_like_candidate_fixes_anchor():
    """Every frame (including the widest) is magnified; DP2 returns ~the same FoV (beta ~ 0); FT2 is accurate."""
    z = np.array([1.5, 1.7, 2.0, 2.5, 3.0])
    f_true = 600 * z
    dp2 = np.full(5, 600.0 * 1.02)
    out, info = U.zoom_sequence(dp2, np.full(5, NAN), f_true, exact_edges(z), "ft2", "all")
    assert info["src"] == ["ft2"] and np.allclose(out, f_true, rtol=1e-9)
    out_z, _ = U.zoom_sequence(dp2, np.full(5, NAN), f_true, exact_edges(z), "ft2", "zoom")
    assert np.allclose(out_z, f_true, rtol=1e-9)  # wide frames corrected too because the anchor came from FT2


def test_isolated_frames_and_components():
    z = np.array([1.0, 2.0, 1.0, 3.0])
    dp2 = np.array([600.0, 700.0, 650.0, 640.0])
    edges = {(0, 1): math.log(2.0)}  # frames 2, 3 isolated
    out, _ = U.zoom_sequence(dp2, np.full(4, NAN), np.full(4, NAN), edges, "max", "all")
    assert out[2] == dp2[2] and out[3] == dp2[3]
    assert np.isclose(out[1], 1200.0) and np.isclose(out[0], 600.0)


def test_residual_pruning_matches_e6():
    try:
        from geo import _legacy  # noqa: F401
        import e6_zoomanchor as e6
    except Exception:  # local env without cv2: covered on the server
        return
    rng = np.random.default_rng(0)
    for _ in range(50):
        T = int(rng.integers(2, 8))
        z = np.exp(rng.uniform(0, 1.2, T))
        edges = {k: v + (rng.normal(0, 0.2) if rng.random() < 0.2 else rng.normal(0, 0.01))
                 for k, v in exact_edges(z).items() if rng.random() < 0.8}
        l, comp = U.relative_log_zoom(T, edges)
        ref = e6.solve(list(range(T)), dict(edges))
        bad = [k for k, e in edges.items() if abs(e - (ref[k[1]][0] - ref[k[0]][0])) > e6.RESID]
        e2 = {k: v for k, v in edges.items() if k not in bad}
        ref = e6.solve(list(range(T)), e2) if bad else ref
        for i in range(T):
            for j in range(T):
                if comp[i] == comp[j]:
                    assert abs((l[j] - l[i]) - (ref[j][0] - ref[i][0])) < 1e-9


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
