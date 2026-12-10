#!/usr/bin/env python3
"""CPU scoring for Sherry 261205, round 1. Inputs are aligned optical-axis Z in m."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

T = 1.25


def inputs(path, min_z, max_z):
    with np.load(path, allow_pickle=False) as data:
        gt = np.asarray(data["gt_m"], dtype=np.float64)
        pred = np.asarray(data["pred_m"], dtype=np.float64)
        mask = np.asarray(data["valid"]) if "valid" in data.files else None
    if gt.shape != pred.shape or gt.ndim != 3 or not all(gt.shape):
        raise ValueError("gt_m and pred_m must have the same nonempty [frames,height,width] shape")
    good = np.isfinite(gt) & (gt > min_z) & (gt <= max_z)
    if mask is not None:
        if mask.shape != gt.shape or mask.dtype != np.bool_:
            raise ValueError("valid must be boolean and match gt_m")
        good &= mask
    n = int(good.sum())
    if not n:
        raise ValueError("empty evaluation mask")
    ratio = np.zeros(n, dtype=np.float64)
    raw = pred[good]
    ok = np.isfinite(raw) & (raw > 0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ratio[ok] = raw[ok] / gt[good][ok]
    ok &= np.isfinite(ratio) & (ratio > 0)
    ratio[~ok] = 0.0
    return ratio, n, int(gt.shape[0]), int((~ok).sum())


def evaluate(ratio, scale):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = ratio * scale
    # Invalid model outputs become zero solely for the error penalty, never a hit.
    invalid = ~np.isfinite(scaled) | (scaled <= 0)
    scaled[invalid] = 0.0
    hits = int(np.count_nonzero((scaled > 1.0 / T) & (scaled < T)))
    return hits, float(np.mean(np.abs(scaled - 1.0)))


def best_scale(ratio):
    """Maximise hits on open intervals (0.8/r, 1.25/r); prefer baseline on ties."""
    r = ratio[ratio > 0]
    base, _ = evaluate(ratio, 1.0)
    if not r.size:
        return 1.0
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        lo, hi = (1.0 / T) / r, T / r
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or not (lo < hi).all():
        raise ValueError("depth ratios exceed numerical range; check that data are metres")
    endpoints = np.concatenate((lo, hi))
    deltas = np.concatenate((np.ones(r.size, dtype=np.int8), -np.ones(r.size, dtype=np.int8)))
    order = np.argsort(endpoints, kind="stable")
    x = endpoints[order]
    starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
    edges = x[starts]
    overlap = np.cumsum(np.add.reduceat(deltas[order], starts, dtype=np.int64))
    # At a shared endpoint, open intervals ending or starting there cannot contribute.
    # Therefore a maximum is attained in an open gap; don't evaluate the endpoints.
    best = int(overlap.max())
    if best <= base:
        return 1.0
    gaps = np.flatnonzero(overlap[:-1] == best)
    left, right = edges[gaps], edges[gaps + 1]
    mids = left + (right - left) / 2.0
    interior = (left < mids) & (mids < right)
    if not np.any(interior):
        raise ArithmeticError("optimal interval has no representable interior")
    mids = mids[interior]
    s = float(mids[np.argmin(np.abs(np.log(mids)))])
    # Refuse to claim an unattained max (e.g. floating-point boundary ambiguity).
    if evaluate(ratio, s)[0] != best:
        raise ArithmeticError("oracle hit count differs from interval sweep; review borderline pixels")
    return s


def score(manifest, out, aggregate, min_z, max_z):
    if not 0 <= min_z < max_z:
        raise ValueError("expected 0 <= min_z < max_z")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"scene", "clip", "split", "npz"}.issubset(rows[0]):
        raise ValueError("nonempty manifest requires scene,clip,split,npz")
    all_rows, seen, scene_split = [], set(), {}
    for row in rows:
        scene, clip, split, name = (row[k].strip() for k in ("scene", "clip", "split", "npz"))
        if not all((scene, clip, split, name)) or split not in {"dev", "holdout"}:
            raise ValueError("scene, clip, npz must be present; split must be dev or holdout")
        key = (scene, clip)
        if key in seen or scene_split.setdefault(scene, split) != split:
            raise ValueError("duplicate clip or a scene split across dev/holdout")
        seen.add(key)
        ratio, n, frames, bad = inputs(manifest.parent / name, min_z, max_z)
        a, ar = evaluate(ratio, 1.0)
        s = best_scale(ratio)
        b, br = evaluate(ratio, s)
        all_rows.append(dict(scene=scene, clip=clip, split=split, frames=frames,
            scored_pixels=n, invalid_predictions=bad, baseline_hits=a, oracle_hits=b,
            baseline_delta1=a/n, oracle_delta1=b/n, oracle_scale_gt_only=s,
            baseline_absrel=ar, oracle_absrel=br))
    groups = {}
    for label in ("dev", "holdout", "all"):
        group = [x for x in all_rows if label == "all" or x["split"] == label]
        if not group:
            continue
        w = [x["scored_pixels"] if aggregate == "pixel" else 1 for x in group]
        val = {k: sum(x[k] * v for x, v in zip(group, w))/sum(w)
               for k in ("baseline_delta1", "oracle_delta1", "baseline_absrel", "oracle_absrel")}
        a, b = val["baseline_delta1"], val["oracle_delta1"]
        gain = (b-a)/a if a else None
        decision = ("undefined_zero_baseline" if gain is None else
                    "stop_below_5_percent" if gain < 0.05 - 1e-12 else
                    "consider_round_2_over_10_percent" if gain > 0.10 + 1e-12 else
                    "consider_round_2_5_to_10_percent")
        groups[label] = dict(**val, clips=len(group), pixels=sum(x["scored_pixels"] for x in group),
                             delta1_points=100*(b-a), relative_gain=gain,
                             recommendation=decision if label == "dev" else "report_only")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"per_clip.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = dict(kind="round1_gt_oracle_not_rgb_only", aggregate=aggregate, min_gt_exclusive_m=min_z,
                   max_gt_inclusive_m=max_z if math.isfinite(max_z) else None,
                   invalid_prediction_policy="zero_for_absrel_and_delta1_miss",
                   jitter="not_evaluated", groups=groups)
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                               allow_nan=False)+"\n", encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--aggregate", choices=["pixel", "clip"], required=True)
    p.add_argument("--min-gt-m", type=float, required=True)
    p.add_argument("--max-gt-m", type=float, required=True)
    a = p.parse_args()
    score(a.manifest, a.out, a.aggregate, a.min_gt_m, a.max_gt_m)


if __name__ == "__main__":
    main()
