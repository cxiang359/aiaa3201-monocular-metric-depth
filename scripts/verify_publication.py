"""Verify compact publication, without pretending raw caches are present."""
from pathlib import Path
import json,csv,re,hashlib,statistics,ast
ROOT=Path(__file__).resolve().parents[1]
def js(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
for p in ROOT.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
for p in ROOT.rglob('*.md'):
    for url in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
        if '://' in url or url.startswith('#'):continue
        dest=(p.parent/url.split('#')[0]).resolve()
        assert dest.is_relative_to(ROOT) and dest.exists(),(p,url)
for module,run in [('part1/classical_stereo','sgbm_final'),('part2/metric_depth','nyu_test_vits')]:
    d=ROOT/module;r=js(d/'results'/run/'run.json')
    hashes=r['source_files'] if run=='sgbm_final' else r['signature']['source_hashes']
    for name,h in hashes.items():assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h,(module,name)
gpu=ROOT/'part2/metric_depth/results/nyu_gpu_resolution_v1'
selection=js(gpu/'selection.json')
assert not selection['test_used_for_selection'] and selection['selected_level']=='0'
assert hashlib.sha256((ROOT/'part2/metric_depth/gpu_experiments/gpu_experiments.py').read_bytes()).hexdigest()==selection['source_sha256']
for folder in ['dev_default','dev_0','dev_5','dev_9','selected_train','selected_test']:
    r=rows(gpu/folder/'metadata.csv');s=js(gpu/folder/'summary.json')
    assert len(r)==s['images_evaluated'] and len({x['matlab_id'] for x in r})==len(r)
    for k in ['absrel','rmse_m','delta1','inference_ms','boundary_band_absrel','non_boundary_absrel']:
        assert abs(statistics.mean(float(x[k]) for x in r)-s['all'][k])<1e-10,(folder,k)
    assert all(len(json.loads(x['intrinsics']))==3 for x in r)
audit=ROOT/'report/audit'
assert len(rows(audit/'failure_labels.csv'))==1449
assert len(rows(audit/'stereo_ablation_per_scene.csv'))==90
print('PASS: Python syntax, Markdown links, frozen CPU/GPU source hashes, six GPU metadata tables, audit counts. Raw depth caches are excluded; pixel-level verification is not claimed here.')
