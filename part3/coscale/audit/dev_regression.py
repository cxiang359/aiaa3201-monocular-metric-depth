"""Audit (original evaluation disk): re-create the 124 development predictions and check them
against the archived hashes and scores. Usage: dev_regression.py <archive_root> predict|score"""
import csv,json,sys,hashlib,time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the coscale package importable
from coscale.variants import FROM_LEGACY
canon = lambda m: FROM_LEGACY.get(m, m)  # archived files use the legacy method keys (E12d, E0_H+, ...)
from coscale import pipeline as cs

base=Path(sys.argv[1]).resolve()
stage=sys.argv[2]
if stage not in ('predict','score'): raise ValueError('choose predict or score')
out=Path(__file__).resolve().parent
r2=base/'round2-exec-20261207'
sys.path[:0]=[str(r2/'round2_cpu'),str(r2/'repro')]
import run_round2 as old
from pilot_cpu import parse_depth

def write_csv(path, rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def fingerprint(z): return hashlib.sha256(np.asarray(z,dtype='<f8',order='C').tobytes()).hexdigest()

lock=cs.load_lock()
dev=base/'expanded'
manifest=old.table(dev/'screen_map.csv')
archive=base/'round3-exec/full'
sealed=out/'dev_prediction_audit.csv'
previous={(x['opaque'],canon(x['method'])):x['prediction_sha256'] for x in old.read(archive/'prediction_hashes.csv')}
scores={}; rows=[]; diff=Counter(); normal=Counter(); agg=defaultdict(list)
if stage=='score':
    old_seal={x['opaque']:x['prediction_sha256'] for x in old.read(sealed)}
    scores={(x['opaque'],canon(x['method'])):x for x in old.read(archive/'per_image.csv')}
    truth=ZipFile(dev/'data/depth.zip')
start=time.monotonic()
for x in manifest:
    op=x['opaque'];paths=[base/'cache'/m/(Path(op).stem+'.npz') for m in cs.MODELS]
    vals=cs.cache_inputs(dev/'screen_rgb'/op,paths,lock)
    z,mask,e5,q=cs.fuse(*vals,lock['fusion'])
    digest=fingerprint(z)
    if digest!=previous[op,'coscale']: raise ValueError(f'coscale hash mismatch: {op}')
    if q['hplus_raw_invalid']==0 and digest!=previous[op,'coscale_s']:
        raise ValueError(f'Full-valid CoScale-S invariant failed: {op}')
    item=dict(opaque=op,prediction_sha256=digest,**q)
    if stage=='score':
        if old_seal[op]!=digest: raise ValueError('prediction changed after sealing')
        gt=parse_depth(truth.read(x['depth']))
        mask=np.isfinite(gt)&(gt>=.001)&(gt<=1000.)
        met,_=old.qual_scores(z,gt,mask,1000.)
        if any(abs(met[k]-float(scores[op,'coscale'][k]))>1e-10 for k in ('absrel','delta1','rmse')):
            raise ValueError(f'score regression: {op}')
        dh=met['absrel']-float(scores[op,'dp2_hplus']['absrel'])
        d6=met['absrel']-float(scores[op,'coscale_sv']['absrel'])
        state=lambda d:'worse' if d>1e-10 else 'better' if d< -1e-10 else 'tie'
        diff[state(d6)]+=1
        if q['hplus_raw_invalid']==0: normal[state(dh)]+=1
        item.update(sequence=x['sequence'],family=x['family'],**met,hplus_absrel_delta=dh,e6_absrel_delta=d6)
        agg[x['sequence']].append([met[k] for k in ('absrel','delta1','rmse')])
    rows.append(item)
branches=dict(Counter(x['branch'] for x in rows))
assert branches==dict(student=13,scaled_hplus=111)
assert sum(x['hplus_raw_invalid']==0 for x in rows)==75
assert sum(x['filled']>0 for x in rows)==36
summary=dict(stage=stage,images=len(rows),caches=3*len(rows),branches=branches,
             full_valid_hash_equal_e5=75,images_with_full_view_fill=36,seconds=round(time.monotonic()-start,3))
if stage=='score':
    assert diff==Counter(better=16,worse=3,tie=105),diff
    assert normal==Counter(better=25,worse=11,tie=39),normal
    out_s=np.mean([np.mean(v,axis=0) for v in agg.values()],axis=0)
    np.testing.assert_allclose(out_s,[.960837,.447384,53.994048],rtol=0,atol=1e-6)
    summary.update(sequence_equal=dict(zip(('absrel','delta1','rmse'),out_s)),vs_e6=dict(diff),normal_vs_hplus=dict(normal))
write_csv(sealed if stage=='predict' else out/'dev_scores.csv',rows)
(out/f'dev_{stage}_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(json.dumps(summary,indent=2))
