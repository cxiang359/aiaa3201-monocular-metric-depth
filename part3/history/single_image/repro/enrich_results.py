"""Attach inference timing and reliability fields without changing scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from pilot_cpu import writecsv
from fusion import depth_candidate

def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))
def j(path):
    return json.loads(path.read_text())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('screen','expanded'), required=True)
    a=parser.parse_args()
    ex=a.phase=='expanded'
    models=['hplus','moge','student']
    mappings=rows(Path('expanded/screen_map.csv' if ex else 'screen_map.csv'))
    prefix=Path('expanded' if ex else '.')
    linked={row['image_id']:Path(row['opaque']).stem for row in mappings}
    runtime={}; metadata={}
    for name in models:
        cache=Path('cache')/name
        present={}
        for kept in ('smoke.json','screen30.json','run.json'):
            if not (cache/kept).exists():
                continue
            run=j(cache/kept)
            for r in run['images']:
                if 'seconds' in r:
                    present[r['id']]=r
            metadata[name+'_'+kept.removesuffix('.json')]={k:v for k,v in run.items() if k!='images'}
        runtime[name]=present
    allrows=rows(prefix/('with_student' if ex else 'score_screen_student')/'per_image.csv')
    allrows+=rows(prefix/'student_only'/'per_image.csv')
    diag={}
    for stem in linked.values():
        with np.load(Path('cache/hplus')/(stem+'.npz'),allow_pickle=False) as h,              np.load(Path('cache/moge')/(stem+'.npz'),allow_pickle=False) as m:
            d=depth_candidate(h['depth'],m['depth'],m['mask'] if 'mask' in m else None)
            diag[stem]=d or {}
    for r in allrows:
        method=r['method']; stem=linked[r['image_id']]
        uses={'E0_H+':['hplus'],'E0_MoGe':['moge'],'E0_Student_PointMap':['student'],
              'E1_GT_FOCAL':['hplus'],'E2_GT_ORACLE':['hplus'],'E3_focal':['hplus','student'],
              'E4_depth':['hplus','moge']}.get(method,models)
        profile=[runtime[model].get(stem,{}) for model in uses]
        r['gpu_inference_s']=sum(x['seconds'] for x in profile) if all('seconds' in x for x in profile) else ''
        r['peak_reserved_gib']=max(x['reserved_gib'] for x in profile) if all('reserved_gib' in x for x in profile) else ''
        r['timed_models']='+'.join(uses)
        r['depth_log_mad']=diag[stem].get('mad','')
        r['depth_grid_log_mad']=diag[stem].get('grid_mad','')
    keys=list(dict.fromkeys(k for r in allrows for k in r))
    allrows=[{k:r.get(k,'') for k in keys} for r in allrows]
    out=prefix/'delivery'
    out.mkdir(exist_ok=True)
    writecsv(out/'per_image.csv',allrows)
    summary=rows(prefix/('with_student' if ex else 'score_screen_student')/'summary.csv')
    summary+=rows(prefix/'student_only'/'summary.csv')
    for row in summary:
        g=[r for r in allrows if r['method']==row['method']]
        times=[r['gpu_inference_s'] for r in g if r['gpu_inference_s']!='']
        mem=[r['peak_reserved_gib'] for r in g if r['peak_reserved_gib']!='']
        row['focal_rel_error']=row.get('focal_rel_error','')
        row['gpu_inference_count']=len(times)
        row['gpu_median_inference_s']=float(np.median(times)) if times else ''
        row['gpu_max_reserved_gib']=max(mem) if mem else ''
    writecsv(out/'summary.csv',summary)
    (out/'run_environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
if __name__=='__main__':
    main()
