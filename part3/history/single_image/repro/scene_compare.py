"""Paired scene comparisons for the custom pilot. Never compare mismatched image sets."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('per_image',type=Path)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--bootstrap',type=int,default=3000)
a=p.parse_args()
with a.per_image.open() as f: rows=list(csv.DictReader(f))
scores=defaultdict(dict)
for r in rows:
    key=(r['group'],r['method'])
    if r['image_id'] in scores[key]: raise ValueError(f'duplicate {key} {r["image_id"]}')
    scores[key][r['image_id']]=r
comparisons=[]
for group in sorted({g for g,m in scores}):
    options=[m for g,m in scores if g==group]
    for ref in ["E0_H+","E0_MoGe","E0_Student_PointMap"]:
        base=scores.get((group,ref),{})
        if not base:continue
        for method in options:
            if method==ref:continue
            candidate=scores[group,method]
            if base.keys()!=candidate.keys(): raise ValueError(f'paired frames differ: {group}/{method}/{ref}')
            seq=defaultdict(list)
            for image, before in base.items():
                after=candidate[image]
                if before['sequence']!=after['sequence'] or before['family']!=after['family']: raise ValueError(image)
                seq[before['family'],before['sequence']].append([float(before['absrel']),float(after['absrel']),
                                                                  float(before['delta1']),float(after['delta1'])])
            seq={k:np.mean(v,axis=0) for k,v in seq.items()}
            fam=defaultdict(list)
            for (family,name),v in seq.items(): fam[family].append(v)
            block=[np.array(fam[k]) for k in sorted(fam)]
            whole=np.concatenate(block).mean(axis=0)
            rng=np.random.default_rng(1207)
            boot=np.stack([np.concatenate([block[i] for i in rng.integers(0,len(block),len(block))]).mean(axis=0)
                           for _ in range(a.bootstrap)])
            diffs=np.array([v[0]-v[1] for v in seq.values()])
            worst=min(seq,key=lambda k:seq[k][0]-seq[k][1])
            comparisons.append(dict(group=group,baseline=ref,method=method,images=len(base),scenes=len(seq),
                   scene_families=len(fam),absrel_baseline=whole[0],absrel_candidate=whole[1],
                   relative_improvement_pct=(100*(whole[0]-whole[1])/whole[0] if whole[0]>0 else None),
                   delta1_change_pp=100*(whole[3]-whole[2]),absrel_gain_95pct=np.quantile(boot[:,0]-boot[:,1],[.025,.975]).tolist(),
                   better_scenes=int((diffs>1e-6).sum()),worse_scenes=int((diffs<-1e-6).sum()),
                   tied_scenes=int((abs(diffs)<=1e-6).sum()),worst_scene=worst[1],
                   worst_scene_absrel_gain=float(diffs.min())))
a.out.write_text(json.dumps(comparisons,indent=2)+'\n')
