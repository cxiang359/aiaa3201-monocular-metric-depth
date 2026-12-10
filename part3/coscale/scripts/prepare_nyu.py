"""Stage official NYU test RGB and filled metric labels as separate manifests."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def write_rows(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    import h5py
    from scipy.io import loadmat

    indices = np.ravel(loadmat(args.splits)["testNdxs"]).astype(int) - 1
    if len(indices) != 654 or len(set(indices)) != 654 or indices.min() < 0:
        raise ValueError("Expected the 654 unique one-based NYU official test indices")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "rgb").mkdir()
    (args.out / "labels").mkdir()
    rgb_rows, truth_rows = [], []
    with h5py.File(args.labeled, "r") as dataset:
        for index in indices:
            sample = f"{index:06d}"
            rgb = dataset["images"][index].transpose(2, 1, 0)
            truth = dataset["depths"][index].T
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or truth.shape != (480, 640):
                raise ValueError(f"Unexpected NYU layout at sample {sample}")
            image = f"rgb/{sample}.png"
            ground_truth = f"labels/{sample}.npy"
            Image.fromarray(rgb).save(args.out / image)
            np.save(args.out / ground_truth, truth, allow_pickle=False)
            rgb_rows.append((sample, image))
            truth_rows.append((sample, sample, "nyu", "nyu", ground_truth))

    write_rows(args.out / "rgb_manifest.csv", ("image_id", "rgb"), rgb_rows)
    write_rows(args.out / "truth.csv", ("image_id", "sequence", "family", "dataset", "truth"), truth_rows)


if __name__ == "__main__":
    main()
