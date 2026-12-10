import csv,json,collections,statistics
from pathlib import Path
def read(n):
 with (Path('results')/n).open() as f:return list(csv.DictReader(f))
a=read('per_image.csv')
s=read('summary.csv'); fam=read('per_family.csv'); b=read('error_breakdown.csv')
rows={r['method']:r for r in s if r['aggregation']=='sequence' and not r['omitted']}
main='E0_Student_PointMap'
sbase={r['family']:float(r['absrel']) for r in fam if r['method']==main}
bases={g:min([r for r in s if r['aggregation']==g and r['method'].startswith('E0') and not r['omitted']],key=lambda r:float(r['absrel'])) for g in ('sequence','image','family')}
out={'primary_fixed_reference':main,'strongest_single':{g:[r['method'],float(r['absrel'])] for g,r in bases.items()},'scores':{},'categories':{},'e6_choices':{},'baseline_roundtrip':{},'repair_cases':{}}
for m,row in rows.items():
 g={x:{k:float(next(r[k] for r in s if r['method']==m and not r['omitted'] and r['aggregation']==x)) for k in ('absrel','delta1','rmse','mean_changed')} for x in ('sequence','image','family')}
 f={r['family']:float(r['absrel']) for r in fam if r['method']==m}
 g['family_win_count']=sum(f[k] < sbase[k]-1e-10 for k in f)
 g['family_error']=f
 g['ablation']={excluded:{scheme:float(next(r['absrel'] for r in s if r['method']==m and r['omitted']==excluded and r['aggregation']==scheme)) for scheme in ('sequence','image','family')} for excluded in ('bandage','ambush')}
 out['scores'][m]=g
for m in ('E0_H+','E0_MoGe',main,'E5_adaptive'):
 rs=[r for r in b if r['method']==m];by=collections.defaultdict(lambda:[0,0.,0]); image=collections.defaultdict(float)
 emo=collections.Counter()
 for r in rs:
  k=r['category'];by[k][0]+=int(r['pixels']);by[k][1]+=float(r['absrel_error_sum']);by[k][2]+=int(r['valid_gt_pixels'])
  image[r['image_id']]+=float(r['absrel_error_sum'])/int(r['total_gt_pixels'])
  if k=='posinf': emo[r['family']]+=float(r['absrel_error_sum'])/int(r['total_gt_pixels'])
 total=sum(v[1] for v in by.values());total_pixel=sum(v[0] for v in by.values())
 out['categories'][m]={'pixel_fraction':{k:v[0]/total_pixel for k,v in by.items()},'error_mass_fraction':{k:v[1]/total for k,v in by.items()},'images_by_cumulative_absrel':sorted(image.items(),key=lambda x:-x[1])[:10],
 'posinf_frame_error_sum_by_family':dict(emo)}
for row in a:
 if row['method']=='E6_select':
  if row['note']=='student_fewer_invalid':out['e6_choices'][row['family']]=out['e6_choices'].get(row['family'],0)+1
 if row['image_id'] in ('bandage_1/0043','ambush_6/0008','mountain_1/0015'):
  out['repair_cases'].setdefault(row['image_id'],{})[row['method']]=[float(row['absrel']),float(row['changed_fraction']),float(row['repaired_error_mass']),float(row['newly_added_error_mass'])]
q=read('baseline_checks.csv')
out['baseline_roundtrip']={'tested_rows':len(q),'max_abs_diff':max(float(r['max_abs_diff']) for r in q),'bad_pixel_counts_exact':all(r['bad_match']=='True' for r in q)}
Path('results/analysis.json').write_text(json.dumps(out,indent=2)+'\n')
