"""Clip-level normalization (p2-p98 per method over the whole clip), same rule as compare_visualize.py.

    python part3/multiclip/make_norm.py <clip dir>      -> <clip dir>/norm_params.json
"""
import json
import sys

import numpy as np

clip = sys.argv[1]
norm = {}
for key, sub in (("DA V2-S (frame-wise)", "da2"), ("VDA-S (video)", "vda")):
    z = np.load(f"{clip}/{sub}/depth.npz")
    norm[key] = [float(x) for x in np.percentile(z["depth"], [2.0, 98.0])]
norm.update({"_percentiles": [2.0, 98.0], "_note": "clip-level, per method"})
json.dump(norm, open(f"{clip}/norm_params.json", "w"), indent=2)
print(json.dumps(norm))
