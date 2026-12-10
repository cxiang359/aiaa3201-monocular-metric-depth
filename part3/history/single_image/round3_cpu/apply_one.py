"""Apply one frozen Round 3 development rule to a single three-model cache triplet."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import round3
p=argparse.ArgumentParser(description=__doc__)
for k in ('round2','hplus','student','config','out'):
    p.add_argument('--'+k,required=True,type=Path)
p.add_argument('--moge',type=Path)
a=p.parse_args()
sys.path[:0]=[str((a.round2/'round2_cpu').resolve()),str((a.round2/'repro').resolve())]
import run_round2 as b, repair as r, fusion
round3.b,round3.r,round3.fusion=b,r,fusion
cfg=json.loads(a.config.read_text())
method=cfg['method']
if method not in ('X_student_primary','E12c_fixed','E11_neighbor','E11_consensus','E11_both','E13','E14_high','E14_strict','E15_neighbor_high','E15_consensus_strict'):
    p.error('only fixed methods, not fold-selected methods, can be applied')
if method!='X_student_primary' and not a.moge:
    p.error('--moge is required for the chosen rule')
acc=[]
shape=None; rgb_hash=None
for name in (('hplus','student') if method=='X_student_primary' else ('hplus','moge','student')):
    with np.load(getattr(a,name),allow_pickle=False) as x:
        d=x['depth'].astype('float64'); q=x['mask'].astype(bool); f=float(x['focal_px']); rgb=str(x['rgb_sha256'])
        if d.ndim!=2 or d.shape!=q.shape or (shape and d.shape!=shape) or (rgb_hash and rgb!=rgb_hash) or not np.isfinite(f) or f<=0:
            raise ValueError(f'Invalid size, registration, or focal length: {name}')
        shape=d.shape; rgb_hash=rgb; acc.append((d,q,f,{}))
if method=='X_student_primary':
    (h,hv,_,_),(s,sv,_,_)=acc
    hv,sv=r.valid(h,hv),r.valid(s,sv)
    dep=round3.student_holes(s,h,sv,hv)
    route,ns,nh='student',int((~sv).sum()),int((~hv).sum())
else:
    method,dep,_,_,route,ns,nh=next(v for v in round3.generate(acc,{'E8_finite':'default','E10_full':'default'},True) if v[0]==method)
np.save(a.out,dep,allow_pickle=False)
print(json.dumps(dict(method=method,route=route,student_invalid=ns,hplus_invalid=nh,prediction_sha256=b.fingerprint(dep))))

