"""Audit the frozen round-one CSV; not an inference method."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
from statistics import mean

def read(p):
    with open(p,newline='') as f: return list(csv.DictReader(f))
def aggregate(rows, field, by):
    gs=defaultdict(list)
    for r in rows:
        gs[r[by]].append(float(r[field]))
    return mean(map(mean,gs.values()))
def run(ref):
    manifest=read(ref/'manifest.csv')
    assert len(manifest)==len({r['image_id'] for r in manifest})==124
    assert {r['group'] for r in manifest}=={'dev'}
    byid={r['image_id']:r for r in manifest}
    bymethod=defaultdict(list)
    for r in read(ref/'per_image.csv'):
        m=byid[r['image_id']]
        assert (m['family'],m['sequence'],m['group'])==(r['family'],r['sequence'],r['group'])
        bymethod[r['method']].append(r)
    for rs in bymethod.values(): assert len(rs)==len({r['image_id'] for r in rs})==124
    compare=[]
    for expected in read(ref/'summary.csv'):
        rs=bymethod[expected['method']]
        actual={k:aggregate(rs,k,'sequence') for k in ('absrel','delta1','rmse')}
        actual['absrel_image_equal']=aggregate(rs,'absrel','image_id')
        for k,v in actual.items(): assert abs(v-float(expected[k]))<1e-12,(k,v,expected[k])
        s=sum(float(r['absrel']) for r in rs)
        worst=sorted(rs,key=lambda r:float(r['absrel']),reverse=True)
        compare.append(dict(method=expected['method'],**actual,
          absrel_family_equal=aggregate(rs,'absrel','family'),
          top3_pct=100*sum(float(r['absrel']) for r in worst[:3])/s,
          top10_pct=100*sum(float(r['absrel']) for r in worst[:10])/s,
          worst=[dict(id=r['image_id'],score=float(r['absrel']),bad=int(r['bad_pixels'])) for r in worst[:3]],
          minus={f:{k:aggregate([r for r in rs if r['family']!=f], 'absrel',k)
                       for k in ('sequence','image_id','family')}
                 for f in ('bandage','ambush')}))
    student={r['image_id']:r for r in bymethod['E0_Student_PointMap']}
    switch=[(r,student[r['image_id']]) for r in bymethod['E5_adaptive'] if int(r['bad_pixels'])>int(student[r['image_id']]['bad_pixels'])]
    s=defaultdict(float)
    for a,b in switch:s[a['family']]+=float(a['absrel'])-float(b['absrel'])
    return dict(images=len(manifest),families=len({r['family'] for r in manifest}),sequences=len({r['sequence'] for r in manifest}),
                use='post-hoc CSV audit, not an RGB-only selector',
                compare=compare,old_gt_mask_switch=dict(n=len(switch),gain_by_family=s,bandage_fraction=s['bandage']/sum(s.values())))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(run(a.reference),indent=2)+'\n')
