import sys, collections, numpy as np
sys.path.insert(0, "."); from calibrate import load_run, run_split
m, cfg = load_run(sys.argv[1]); d, de, sg = run_split(m, cfg, "dev"); y = d["y"].numpy()
g = collections.defaultdict(list)
for i, mm in enumerate(d["meta"]):
    g[(mm["kind"] == "full", mm["dataset"], mm["crop_factor"])].append(i)
print("full | ds | z | n | med y% | med Delta% | med|err| raw% | med|err| dp2% | med sigma")
for k in sorted(g):
    ix = np.array(g[k])
    print(k, len(ix), *(round(100 * float(v), 1) for v in (np.median(y[ix]), np.median(de[ix]), np.median(abs(de[ix] - y[ix])), np.median(abs(y[ix])))), round(float(np.median(sg[ix])), 3))
