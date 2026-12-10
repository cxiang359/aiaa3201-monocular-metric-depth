"""Paired readout of the six held-out Sintel sequences; no model inputs or tuning."""
import csv,json,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the coscale package importable
from coscale.variants import FROM_LEGACY
canon = lambda m: FROM_LEGACY.get(m, m)  # archived files use the legacy method keys (E12d, E0_H+, ...)
root=Path(sys.argv[1])
score=root/'scored_holdout_20261208'
sealed=root/'sealed_holdout_20261208'
out=root/'readout_holdout_20261208'
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def emit(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
k=('absrel','delta1','rmse')
read=[x for x in table(score/'per_image.csv') if x['protocol']=='main']
truth=table(root/'staged_holdout/truth.csv')
branches=table(sealed/'branches.csv')
d={(x['image_id'],canon(x['method'])):np.array([float(x[n]) for n in k]) for x in read}
meta={x['image_id']:x for x in truth}
br={x['image_id']:x for x in branches}
methods=sorted({canon(r['method']) for r in read})
assert len(meta)==len(br)==300 and set(br)==set(meta)
assert len(methods)==9 and len(read)==len(d)==2700 and set(d)=={(i,m) for i in meta for m in methods}
seqs=sorted({x['sequence'] for x in truth});families=sorted({x['family'] for x in truth})
assert len(seqs)==6 and len(families)==3
h='dp2_hplus';e='coscale'
group=lambda i:'Hplus_full_valid' if int(br[i]['hplus_raw_invalid'])==0 else 'Hplus_has_invalid'
index=sorted(meta)
sign=lambda n: 'tie' if abs(n)<1e-10 else 'better' if n<0 else 'worse'
pair=[]
for i in index:
    ha=d[i,h];ea=d[i,e];e6=d[i,'coscale_sv']
    pair.append(dict(image_id=i,sequence=meta[i]['sequence'],family=meta[i]['family'],stratum=group(i),
                     branch=br[i]['branch'],filled=br[i]['filled'],scale=br[i]['scale'],
                     hplus_raw_invalid=br[i]['hplus_raw_invalid'],
                     absrel_delta_vs_hplus=ea[0]-ha[0],delta1_delta_vs_hplus=ea[1]-ha[1],
                     rmse_delta_vs_hplus=ea[2]-ha[2],absrel_delta_vs_coscale_sv=ea[0]-e6[0]))
summary=[]
def add(label,key,ids,weight):
    if not ids: return
    buckets=defaultdict(list)
    for i in ids:buckets[i if weight=='image' else meta[i][weight]].append(i)
    for m in methods:
        baseline=np.mean([np.mean([d[i,h] for i in ii],axis=0) for ii in buckets.values()],axis=0)
        a=np.mean([np.mean([d[i,m] for i in ii],axis=0) for ii in buckets.values()],axis=0)
        relative=np.array([-1,1,-1])*np.divide(a-baseline,baseline,out=np.full(3,np.nan),where=baseline!=0)*100
        dd=np.array([d[i,m][0]-d[i,h][0] for i in ids])
        cc=Counter(map(sign,dd))
        summary.append(dict(scope=label,key=key,weight=weight,images=len(ids),groups=len(buckets),method=m,
          **dict(zip(k,a)),absrel_gain_pct=relative[0],delta1_gain_pct=relative[1],rmse_gain_pct=relative[2],
          delta1_gain_pp=(a[1]-baseline[1])*100,absrel_better=cc['better'],absrel_tie=cc['tie'],
          absrel_worse=cc['worse'],worst_absrel_delta=float(dd.max())))
for weight in ('image','sequence','family'):add('holdout','all',index,weight)
for key in seqs:add('sequence',key,[i for i in index if meta[i]['sequence']==key],'image')
for key in families:add('family',key,[i for i in index if meta[i]['family']==key],'sequence')
for key in ('Hplus_full_valid','Hplus_has_invalid'):add('stratum',key,[i for i in index if group(i)==key],'image')
out.mkdir(exist_ok=False)
emit(out/'paired_frames.csv',pair)
emit(out/'holdout_readout.csv',summary)
q=[x for x in summary if canon(x['method']) in (e,h,'coscale_sv','student_fill') and not (x['scope']=='holdout' and x['weight']!='sequence')]
for x in q: print(x['scope'],x['key'],canon(x['method']),*(round(x[m],6) for m in k),'gain',round(x['absrel_gain_pct'],4),'better/tie/worse',x['absrel_better'],x['absrel_tie'],x['absrel_worse'])
print('coscale vs coscale_sv AbsRel:',dict(Counter(sign(x['absrel_delta_vs_coscale_sv']) for x in pair)))
print('Filling:',sum(int(x['filled'])>0 for x in pair),'Branches:',dict(Counter(x['branch'] for x in pair)))
