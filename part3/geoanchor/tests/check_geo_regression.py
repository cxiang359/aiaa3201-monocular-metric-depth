"""Regression check on the server: the R0 focal recomputed from GeoAnchor's stored votes must equal the frozen
check-3 / E3v R0 result for every dev clip (same planes, pairs, RNG sequence; code plan section 6).

    env/bin/python code/part3/geoanchor/tests/check_geo_regression.py --check3 ~/p3_gap/geoanchor/check3/check3.json
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import GEO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check3", default=os.path.expanduser("~/p3_gap/geoanchor/check3/check3.json"))
    a = ap.parse_args()
    ref = {r["clip"]: r for r in json.load(open(a.check3))["clips"]}
    n, bad = 0, []
    for p in sorted(glob.glob(f"{GEO}/*.npz")):
        name = os.path.basename(p)[:-4]
        if name not in ref:
            continue
        g = np.load(p)
        f_ref = ref[name]["settings"]["R0"]["f_struct"]
        f_new = None if not np.isfinite(g["r0"]) else float(g["r0"])
        n += 1
        if (f_ref is None) != (f_new is None) or (f_ref is not None and not math.isclose(f_ref, f_new, rel_tol=1e-9)):
            bad.append((name, f_ref, f_new))
    print(f"{n} dev clips compared, {len(bad)} mismatches", bad[:5])
    sys.exit(1 if bad or n == 0 else 0)


if __name__ == "__main__":
    main()
