"""Compact decision table and completed-run certification from Round 3 CSVs."""
import argparse, csv, json
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('run_root',type=Path)
a=p.parse_args()
root=a.run_root.resolve()
def read(f):
    with f.open(newline='') as h:return list(csv.DictReader(h))
rr=read(root/'replica/per_image.csv')
rcheck=read(root/'replica/baseline_checks.csv')
rstats={(x['method'],x['aggregation'],x['omitted']):x for x in read(root/'replica/summary.csv')}
assert (root/'replica/prediction_hashes.csv').read_bytes()==(root/'replica_clean/prediction_hashes.csv').read_bytes()
main=lambda x:(float(x['absrel']),float(x['delta1']),float(x['rmse']))
rep=rstats['E12c','sequence','']
counts=Counter(x['branch'] for x in rr if x['method']=='E12c')
headline=dict(replica_E12c=main(rep),replica_branches=counts,
    replica_image_absrel=float(rstats['E12c','image','']['absrel']),
    replica_no_ambush_absrel=float(rstats['E12c','sequence','ambush']['absrel']),
    baseline_rows=len(rcheck),baseline_max_diff=max(float(q['max_abs_diff']) for q in rcheck))
targets=[.7472,.4157,54.68]
assert counts=={'student':13,'e10':111} and all(abs(x-y)<d for x,y,d in zip(main(rep),targets,[.00015,.00015,.015]))
print('REPLICA',json.dumps(headline),flush=True)
if not (root/'full.ready').exists(): quit()
rr=read(root/'full/per_image.csv')
stats={(x['method'],x['aggregation'],x['omitted']):x for x in read(root/'full/summary.csv')}
fm={(x['method'],x['family']):float(x['absrel']) for x in read(root/'full/per_family.csv') if x['aggregation']=='image'}
boot={x['method']:x for x in read(root/'full/bootstrap.csv')}
caps={(x['method'],x['protocol'],x['cap_m']):float(x['absrel']) for x in read(root/'full/cap_sensitivity.csv') if x['aggregation']=='sequence'}
base='E0_Student_PointMap'
orig=['E0_H+',base,'E0_MoGe']
ref=['E0_H+','E0_MoGe',base,'X_student_primary','E6_select','E8_finite','E10_full']
best=[min(main(stats[m,'sequence',''])[0] for m in orig),max(main(stats[m,'sequence',''])[1] for m in orig),min(main(stats[m,'sequence',''])[2] for m in orig)]
families=sorted({x['family'] for x in rr})
ms=sorted({x['method'] for x in rr})
def gain(x,y): return (y-x)/y
comparisons=[]; ideas=[]
for m in ms:
    x=main(stats[m,'sequence',''])
    xi=main(stats[m,'image',''])
    wins=sum(fm[m,f]<fm[base,f]-1e-10 for f in families)
    omitted={f:gain(float(stats[m,'sequence',f]['absrel']),float(stats[base,'sequence',f]['absrel'])) for f in families}
    flag=(gain(x[0],best[0])>.10 and xi[0]<min(float(stats[z,'image','']['absrel']) for z in orig) and x[1]>best[1] and x[2]<best[2] and wins>=5 and omitted['ambush']>0 and omitted['bandage']>0)
    lo=float(boot[m]['low']); hi=float(boot[m]['high'])
    ideas.append(dict(method=m,sequence_absrel=x[0],sequence_delta1=x[1],sequence_rmse=x[2],
         image_absrel=xi[0],wins=wins,no_ambush=omitted['ambush'],no_bandage=omitted['bandage'],
         paired_low=lo,paired_high=hi,joint100_gain=gain(caps[m,'joint','100.0'],caps[base,'joint','100.0']),
         fixed100_1000_gain=gain(caps[m,'fixed_truth_100m','1000.0'],caps[base,'fixed_truth_100m','1000.0']),
         task_target_met=flag))
    for z in ref:
        for how in ('sequence','image','family'):
            y=main(stats[z,how,'']); xx=main(stats[m,how,''])
            comparisons.append(dict(method=m,reference=z,aggregation=how,absrel_rel_gain=gain(xx[0],y[0]),delta1_points=100*(xx[1]-y[1]),rmse_delta_m=xx[2]-y[2]))
for where,tab in [('decision.csv',ideas),('baseline_comparisons.csv',comparisons)]:
    with (root/'full'/where).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
(root/'full/replica_certification.json').write_text(json.dumps(headline,indent=2)+'\n')
# Per-image array equivalence on the real cache, not only aggregate agreement.
sealed={(x['opaque'],x['method']):x['prediction_sha256'] for x in read(root/'full/prediction_hashes.csv')}
br=[x for x in rr if x['method']=='E12c']
e6={x['opaque']:x['branch'] for x in rr if x['method']=='E6_select'}
for x in br:
    op=x['opaque']
    assert x['branch']==e6[op]
    py='X_student_primary' if x['branch']=='student' else 'E10_full'
    assert sealed[op,'E12c']==sealed[op,py],op
cap_ref=root.parent/'round2-exec-20261207/results/cap_sensitivity.csv'
prev_checks=[]
if cap_ref.is_file():
    co={(x['method'],x['cap_m']):x for x in read(root/'full/cap_sensitivity.csv') if x['aggregation']=='sequence' and x['protocol']=='joint'}
    for x in read(cap_ref):
        idx=(x['method'],x['cap_m'])
        if idx in co:
            now=co[idx]
            err=max(abs(float(x[v])-float(now[v])) for v in ('absrel','delta1','rmse'))
            assert err<1e-10 and int(now['images'])==int(x['n']),(idx,err)
            prev_checks.append(err)
headline.update(exact_real_branch_checks=len(br),previous_cap_checks=len(prev_checks),previous_cap_max_diff=max(prev_checks,default=None),full_sealed_predictions=len(sealed))
(root/'full/replica_certification.json').write_text(json.dumps(headline,indent=2)+'\n')

print('BEST_RAW',best)
for x in sorted(ideas,key=lambda x:x['sequence_absrel']):print(json.dumps(x))

