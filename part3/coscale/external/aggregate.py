"""Aggregate per-image external scores: main table, paired ablations with bootstrap CIs, per-scene means."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from score_external import METHODS, csv_rows, write_csv

METRICS = ("absrel", "delta1", "rmse")
PAIRS = [("dp2_hplus", "coscale"), ("dp2_hplus", "coscale_s"), ("coscale_s", "coscale_sv"),
         ("coscale_sv", "coscale"), ("coscale_lr", "coscale")]


def paired_interval(delta, groups, group_equal):
    groups = np.asarray(groups)
    buckets = [delta[groups == key] for key in sorted(set(groups))]
    sums = np.array([g.sum(axis=0) for g in buckets])
    counts = np.array([len(g) for g in buckets])
    rng = np.random.default_rng(3201)
    draws = rng.integers(len(buckets), size=(2000, len(buckets)))
    if group_equal:
        values = (sums / counts[:, None])[draws].mean(axis=1)
    else:
        values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return np.quantile(values, [.025,.975], axis=0), len(buckets)


def summarize(rows):
    by_set = defaultdict(dict)
    for r in rows:
        d = by_set[r["dataset"], r["protocol"]].setdefault(r["image_id"], {})
        if r["method"] in d:
            raise ValueError("duplicate metric row")
        d[r["method"]] = r
    main, paired, scenes = [], [], []
    for (dataset, protocol), items in sorted(by_set.items()):
        imgs = [items[k] for k in sorted(items)]
        if any(set(d) != set(METHODS) or len({r["pixels"] for r in d.values()}) != 1 for d in imgs):
            raise ValueError("method coverage or valid-pixel count mismatch")
        groups = [d["dp2_hplus"]["group"] or d["dp2_hplus"]["image_id"] for d in imgs]
        scene_names = np.array([d["dp2_hplus"]["scene"] or d["dp2_hplus"]["image_id"] for d in imgs])
        if dataset == "eth3d" and np.any(scene_names != np.asarray(groups)):
            raise ValueError("ETH3D bootstrap groups must be scene names")
        mat = {m: np.array([[float(d[m][k]) for k in METRICS] for d in imgs]) for m in METHODS}
        if any(not np.isfinite(x).all() for x in mat.values()):
            raise ValueError("non-finite metric")
        for m, arr in mat.items():
            means = []
            for scene in sorted(set(scene_names)):
                selected = arr[scene_names == scene]
                mean = selected.mean(axis=0)
                means.append(mean)
                scenes.append(dict(dataset=dataset, protocol=protocol, method=m, scene=scene,
                                   images=len(selected), **dict(zip(METRICS, mean))))
            weights = [("image", arr.mean(axis=0))]
            if dataset == "eth3d":
                weights.insert(0, ("scene", np.mean(means, axis=0)))
            for weight, avg in weights:
                main.append(dict(dataset=dataset, protocol=protocol, method=m, weight=weight,
                                 images=len(arr), **dict(zip(METRICS, avg))))
        for ref, new in PAIRS:
            delta = (mat[new] - mat[ref]) * np.array([-1., 1., -1.])
            intervals, n = paired_interval(delta, groups, dataset == "eth3d")
            for j, key in enumerate(METRICS):
                improve = delta[:, j]
                paired.append(dict(dataset=dataset, protocol=protocol, baseline=ref, candidate=new,
                                   metric=key, images=len(imgs), clusters=n, wins=np.sum(improve>0),
                                   ties=np.sum(improve==0), losses=np.sum(improve<0),
                                   worst_improvement=float(improve.min()),
                                   low95=intervals[0,j], high95=intervals[1,j]))
    return main, paired, scenes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    for name, rows in zip(("main_metrics", "paired_ablation", "per_scene"), summarize(csv_rows(a.input)), strict=True):
        write_csv(a.out / (name+".csv"), rows)
