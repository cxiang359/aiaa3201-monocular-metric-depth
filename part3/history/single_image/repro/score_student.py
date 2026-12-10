"""Score raw MetricAnything Student depth with the same fixed mask and macro averages."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from pilot_cpu import load_truth, metrics, writecsv

p=argparse.ArgumentParser(description=__doc__)
for option in ('map','depth','cache','out'):
    p.add_argument('--'+option,required=True,type=Path)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
with a.map.open(newline='') as src:
    pairs=list(csv.DictReader(src))
rows=[]
with ZipFile(a.depth) as dz:
    for r in pairs:
        z,k,mask=load_truth(dz,r)
        stem=Path(r['opaque']).stem
        with np.load(a.cache/(stem+'.npz'),allow_pickle=False) as data:
            d,f=data['depth'],float(data['focal_px'])
            if z.shape!=d.shape:
                raise ValueError(f'Shape mismatch for {stem}: {d.shape} != {z.shape}')
            rows.append(dict(image_id=r['image_id'],family=r['family'],sequence=r['sequence'],group=r['group'],
                             method='E0_Student_PointMap',focal_px=f,gt_focal_px=float(k[0,0]),
                             focal_rel_error=abs(f/k[0,0]-1.),**metrics(d,z,mask)))
writecsv(a.out/'per_image.csv', rows)
summary=[]
for group in sorted({r['group'] for r in rows}):
    items=[r for r in rows if r['group']==group]
    g=defaultdict(list)
    for r in items:
        g[r['sequence']].append(r)
    summary.append(dict(method='E0_Student_PointMap',group=group,images=len(items),scenes=len(g),
                        families=len({r['family'] for r in items}),absrel_image_equal=float(np.mean([r['absrel'] for r in items])),
                        **{m:float(np.mean([np.mean([r[m] for r in v]) for v in g.values()])) for m in ('absrel','delta1','rmse','focal_rel_error')}))
writecsv(a.out/'summary.csv',summary)
