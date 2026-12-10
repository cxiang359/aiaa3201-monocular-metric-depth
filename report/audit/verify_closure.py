"""Independent consistency checks of supplemental evidence, no model calls."""
from pathlib import Path
import csv,json,hashlib,sys,statistics
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'part2/metric_depth'))
import runtime
import numpy as np
def js(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
stereo=rows(ROOT/'stereo_ablation_per_scene.csv');assert len(stereo)==90
for s in rows(ROOT/'stereo_ablation_summary.csv'):
    r=[r for r in stereo if r['preprocess']==s['preprocess'] and r['uniqueness']==s['uniqueness']]
    assert len(r)==15 and len({x['scene'] for x in r})==15
    for k in ['coverage','mae_valid_px','bad0_5_invalid_as_bad','bad2_invalid_as_bad']:
        assert abs(statistics.mean(float(x[k]) for x in r)-float(s[k]))<1e-12
for r in stereo:
    assert 1-float(r['coverage'])-1e-12<=float(r['bad2_invalid_as_bad'])<=float(r['bad0_5_invalid_as_bad'])<=1
labels=rows(ROOT/'failure_labels.csv');assert len(labels)==1449 and len({r['matlab_id'] for r in labels})==1449
for r in rows(ROOT/'failure_group_summary.csv'):
    v=[x for x in labels if x['split']==r['split']]
    assert len(v)==int(r['total_images']) and sum(int(x[r['phenomenon']]) for x in v)==int(r['images'])
regions=rows(ROOT/'469_reflection_regions.csv');parts=regions[:2];whole=regions[2]
assert sum(int(x['pixels']) for x in parts)==int(whole['pixels'])
weighted=sum(int(x['pixels'])*float(x['absrel_vs_filled']) for x in parts)/int(whole['pixels'])
assert abs(weighted-float(whole['absrel_vs_filled']))<1e-6
c=js(ROOT/'confidence_run.json');assert len(c['ids'])==15
for name,h in c['files'].items():
    p=ROOT/'full_outputs'/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    with np.load(p) as z:
        assert z['depth'].shape==z['confidence'].shape==(480,640)
        assert z['intrinsics'].shape==(3,3) and z['points'].shape==(3,480,640)
        assert all(np.isfinite(z[k]).all() for k in z.files)
deciles=rows(ROOT/'confidence_deciles.csv');assert len(deciles)==150
for image_id in c['ids']:
    v=[r for r in deciles if int(r['matlab_id'])==image_id]
    assert {int(r['confidence_decile_low_to_high']) for r in v}==set(range(1,11))
    assert sum(int(r['pixels']) for r in v)==238560
result={'status':'pass','stereo_scene_variant_records':90,'phenomenon_labeled_images':1449,'complete_confidence_outputs_checked':15,'confidence_decile_rows':150,'roi_partition_consistent':True,'scope':'Local supplementary files only; HPC raw depth arrays are not included in downloaded small-results package.'}
(ROOT/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
