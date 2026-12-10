"""GeoAnchor-U: one training-free rule set unifying StructFocal (E2), the fine-tuned focal head (FT2), ZoomAnchor (E6)
and Mode Z's anchor + relative-edge propagation (UNIFIED_PLAN.md). Pure numpy; Depth Pro 2 stays frozen and every
method only changes the focal length (depth = f / (W inv)).

Routing (no GT, no EXIF; the zoom flag is DECLARED by the caller, never detected - check 2 / 2b):
  S  single image (T = 1)             -> Depth Pro 2's own focal, bit for bit (E7)
  V  video (default)                  -> one focal per clip: candidates gated one-sidedly against DP2 (E2)
  Z  declared zoom sequence (T >= 2)  -> E6 relative log zoom per connected component; one absolute anchor decided
                                         on the wide frames only (same candidates and gate); propagated by the zoom

Frozen constants: TAU = 1.15 (E2 gate), WIDE = log 1.2 (E6 gate), RESID = 0.05 (E6 edge pruning).
Discrete choices made on dev only (UNIFIED_PLAN.md 2.5): candidate RULE and Z FRAME_RULE.
"""
import math

import numpy as np

TAU = 1.15
WIDE = math.log(1.2)
RESID = 0.05
RULES = ("struct", "ft2", "struct_first", "min", "max")
FRAME_RULES = ("all", "ratio")          # stage-3 selection (STAGE3_PLAN M3); "zoom" kept for ablations only
ANCHORS = ("widest", "wideset")         # stage 3 (M1): widest frame only; "wideset" = UNIFIED_PLAN v1 (ablation)


def _ok(v):
    return v is not None and np.isfinite(v) and v > 0


def pick(f0, cands, rule, tau=TAU):
    """One-sided gate: a candidate is admissible only if candidate / f0 >= tau (both DP2 and FT2 fail by guessing
    the focal too SHORT, so a larger candidate is the only direction worth trusting). Returns (focal, source)."""
    ok = {k: float(v) for k, v in cands.items() if _ok(v) and v / f0 >= tau}
    if rule == "struct":
        k = "struct" if "struct" in ok else None
    elif rule == "ft2":
        k = "ft2" if "ft2" in ok else None
    elif rule == "struct_first":
        k = "struct" if "struct" in ok else ("ft2" if "ft2" in ok else None)
    elif rule == "min":
        k = min(ok, key=ok.get) if ok else None
    elif rule == "max":
        k = max(ok, key=ok.get) if ok else None
    else:
        raise ValueError(rule)
    return (ok[k], k) if k else (float(f0), "dp2")


def single(f0):
    """S: a single image is never corrected (E7: single-image geometry is too noisy for any gate)."""
    return float(f0)


def video(f0, f_struct, f_ft2, rule):
    """V: one focal per clip. f0 = Depth Pro 2 video-mode clip focal; f_struct = StructFocal clip vote (E2);
    f_ft2 = FT2 clip focal (median FoV of the first 16 frames, Depth Pro 2's own rule)."""
    return pick(f0, dict(struct=f_struct, ft2=f_ft2), rule)


def components(T, edges):
    adj = {i: set() for i in range(T)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    comp, seen = [], set()
    for i in range(T):  # same traversal as e6_zoomanchor.solve (first node of each component fixes the gauge)
        if i in seen:
            continue
        stack, c = [i], []
        seen.add(i)
        while stack:
            u = stack.pop()
            c.append(u)
            for v in adj[u] - seen:
                seen.add(v)
                stack.append(v)
        comp.append(c)
    return comp


def _lsq(T, edges):
    l = np.zeros(T)
    comp_of = np.zeros(T, dtype=int)
    for ci, c in enumerate(components(T, edges)):
        idx = {u: k for k, u in enumerate(c)}
        E = [(i, j, e) for (i, j), e in edges.items() if i in idx]
        comp_of[c] = ci
        if not E:
            continue
        M = np.zeros((len(E) + 1, len(c)))
        b = np.zeros(len(E) + 1)
        for r, (i, j, e) in enumerate(E):
            M[r, idx[j]], M[r, idx[i]], b[r] = 1, -1, e
        M[-1, 0] = 1
        x = np.linalg.lstsq(M, b, rcond=None)[0]
        for u in c:
            l[u] = x[idx[u]]
    return l, comp_of


def relative_log_zoom(T, edges):
    """E6 exactly: LSQ log zoom per connected component; edges with residual > RESID dropped once, then re-solved.
    edges: {(i, j): log s_ij} meaning frame j is magnified by s_ij relative to frame i.
    Returns l [T] (gauge per component arbitrary) and component id [T]."""
    edges = dict(edges)
    l, comp = _lsq(T, edges)
    bad = [k for k, e in edges.items() if abs(e - (l[k[1]] - l[k[0]])) > RESID]
    if bad:
        for k in bad:
            edges.pop(k)
        l, comp = _lsq(T, edges)
    return l, comp


def _to_widest(f, rel, W):
    """Median over the wide frames of each frame's focal referred back to the widest frame: log f_i - rel_i."""
    v = [math.log(f[i]) - rel[i] for i in W if _ok(f[i])]
    return math.exp(float(np.median(v))) if v else float("nan")


def zoom_sequence(f_dp2, f_struct, f_ft2, edges, rule, frame_rule, tau=TAU, anchor="widest"):
    """Z: per-frame focals for a declared zoom sequence.

    f_dp2 [T]: Depth Pro 2 per-frame focal (the fallback, always valid); f_struct, f_ft2 [T]: per-frame candidates
    (NaN where missing). Each connected component of the registration graph is handled on its own; isolated frames
    keep Depth Pro 2.
      1. rel_i = l_i - min l (>= 0, magnification over the component's widest frame); anchor set W =
         widest: the widest frame(s) only (rel_i < 1e-9; stage 3, M1, = E6's anchor);
         wideset: {rel_i < WIDE} (UNIFIED_PLAN v1);
      2. every candidate is referred to the widest frame and pooled over W (median); the anchor a is chosen ONCE for
         the whole anchor set with the same one-sided gate as V;
      3. propagated focal p_i = a * exp(rel_i);
      4. frame rule: all -> p_i; zoom -> p_i on magnified frames (rel_i >= WIDE), and on wide frames only if the
         anchor came from a candidate; ratio -> p_i where p_i / f_dp2_i >= tau.
    Returns f [T], info dict (per-frame rel, adopted flags, anchor source per component)."""
    f_dp2 = np.asarray(f_dp2, dtype=np.float64)
    T = len(f_dp2)
    if T == 1:
        return np.array([single(f_dp2[0])]), dict(rel=np.zeros(1), adopted=np.zeros(1, bool), src=["single"])
    f_struct = np.asarray(f_struct, dtype=np.float64)
    f_ft2 = np.asarray(f_ft2, dtype=np.float64)
    l, comp = relative_log_zoom(T, edges)
    out, adopted, rel_all, srcs = f_dp2.copy(), np.zeros(T, bool), np.zeros(T), []
    for ci in np.unique(comp):
        c = np.flatnonzero(comp == ci)
        if len(c) < 2:
            continue
        rel = l - l[c].min()
        rel_all[c] = rel[c]
        if anchor == "widest":
            W = [i for i in c if rel[i] < 1e-9]
        elif anchor == "wideset":
            W = [i for i in c if rel[i] < WIDE]
        else:
            raise ValueError(anchor)
        a0 = _to_widest(f_dp2, rel, W)
        a, src = pick(a0, dict(struct=_to_widest(f_struct, rel, W), ft2=_to_widest(f_ft2, rel, W)), rule, tau)
        srcs.append(src)
        for i in c:
            p = a * math.exp(rel[i])
            if frame_rule == "all":
                use = True
            elif frame_rule == "zoom":
                use = rel[i] >= WIDE or src != "dp2"
            elif frame_rule == "ratio":
                use = p / f_dp2[i] >= tau
            else:
                raise ValueError(frame_rule)
            if use:
                out[i], adopted[i] = p, True
    return out, dict(rel=rel_all, adopted=adopted, src=srcs)
