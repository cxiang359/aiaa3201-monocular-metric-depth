"""Pairwise registration for Mode Z edges: E6's SIFT + ratio test + RANSAC similarity with its frozen constants
(`e6_zoomanchor.register`), returning the same log zoom plus edge-quality statistics (plan section 6.2).

Convention (as E6): s > 1 means frame b shows a view magnified relative to frame a, so with a shared optical centre
f_b = s f_a and x_b - x_a = log s.
"""
import math

import cv2
import numpy as np

from . import _legacy  # noqa: F401
import e6_zoomanchor as e6  # noqa: E402

_SIFT = None
_BF = None


def _tools():
    global _SIFT, _BF
    if _SIFT is None:
        _SIFT, _BF = cv2.SIFT_create(nfeatures=8000), cv2.BFMatcher(cv2.NORM_L2)
    return _SIFT, _BF


def features(gray):
    return _tools()[0].detectAndCompute(gray, None)


def register(fa, fb, shape):
    """Same acceptance rule and log zoom as e6.register; None if rejected. shape = (H, W) of both frames."""
    (ka, da), (kb, db) = fa, fb
    bf = _tools()[1]
    if da is None or db is None or len(ka) < e6.MIN_INL or len(kb) < e6.MIN_INL:
        return None
    m = [p[0] for p in bf.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < e6.RATIO * p[1].distance]
    if len(m) < e6.MIN_INL:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    A, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=e6.RANSAC_PX,
                                         maxIters=5000, confidence=0.999)
    if A is None:
        return None
    n = int(inl.sum())
    s = float(np.hypot(A[0, 0], A[1, 0]))
    if n < e6.MIN_INL or n / len(m) < e6.MIN_INL_RATIO or not (1 / e6.SMAX <= s <= e6.SMAX):
        return None
    k = inl.ravel().astype(bool)
    proj = pa[k] @ A[:, :2].T + A[:, 2]
    res = np.linalg.norm(proj - pb[k], axis=1)
    H, W = shape
    diag = math.hypot(W, H)
    hull = cv2.convexHull(pa[k]) if k.sum() >= 3 else None
    cover = float(cv2.contourArea(hull) / (W * H)) if hull is not None else 0.0
    # centre consistency: a pure zoom about the image centre maps the centre to itself
    c = np.array([(W - 1) / 2, (H - 1) / 2], np.float32)
    shift = float(np.linalg.norm(A[:, :2] @ c + A[:, 2] - c) / diag)
    return dict(logs=math.log(s), inliers=n, ratio=n / len(m), resid=float(np.median(res)) / diag,
                rot=float(math.degrees(math.atan2(A[1, 0], A[0, 0]))), cover=cover, shift=shift)


def all_pairs(grays):
    """Register every frame pair (i < j). Returns list of (i, j, stats) for accepted pairs and the attempt count."""
    F = [features(g) for g in grays]
    shape = grays[0].shape[:2]
    out = []
    for i in range(len(grays)):
        for j in range(i + 1, len(grays)):
            r = register(F[i], F[j], shape)
            if r is not None:
                out.append((i, j, r))
    return out, len(grays) * (len(grays) - 1) // 2
