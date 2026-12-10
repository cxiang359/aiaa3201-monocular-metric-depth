"""Independent split/selection replay and full-resolution paired metric audit."""
from pathlib import Path
import csv
import hashlib
import json
import sys
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PART2=next(p for p in [PROJECT/'part2',PROJECT/'part2/metric_depth'] if (p/'protocol.py').is_file())
sys.path.insert(0,str(PART2));import runtime
import cv2,h5py
from scipy.io import loadmat

def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def independent_transform(raw,rgb,parameters,settings):
    p=np.maximum(raw*np.float32(parameters['a'])+np.float32(parameters['b']),np.float32(.000001)).astype(np.float32)
    if settings['name']=='none':return p.copy()
    guide=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    width=2*settings['radius']+1
    mean=lambda v:cv2.blur(v,(width,width),borderType=cv2.BORDER_REFLECT_101)
    mi=mean(guide);mp=mean(p)
    coefficient=(mean(guide*p)-mi*mp)/(np.maximum(mean(guide*guide)-mi*mi,0)+settings['epsilon'])
    intercept=mp-coefficient*mi
    filtered=mean(coefficient)*guide+mean(intercept)
    return np.maximum((1-settings['blend'])*p+settings['blend']*filtered,np.float32(.000001)).astype(np.float32)


def independent_metrics(pred,gt,cfg):
    mask=np.zeros((480,640),bool);mask[45:471,41:601]=True
    mask&=np.isfinite(gt)&(gt>.001)&(gt<10)
    p=np.clip(pred,.001,10).astype(np.float64)[mask];g=gt.astype(np.float64)[mask]
    result={'absrel':float(np.mean(np.abs(p-g)/g)),'rmse_m':float(np.sqrt(np.mean((p-g)**2))),'delta1':float(np.mean(np.maximum(p/g,g/p)<1.25))}
    interior=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    def detect(d):
        d=np.clip(d,.001,10);edges=np.zeros((480,640),bool)
        edges[:,:-1]|=np.abs(np.diff(d,axis=1))>cfg['edge_threshold_m']
        edges[:-1,:]|=np.abs(np.diff(d,axis=0))>cfg['edge_threshold_m']
        return edges&interior
    pe=detect(pred);ge=detect(gt);kernel=np.ones((2*cfg['edge_tolerance_px']+1,)*2,np.uint8)
    precision=float(np.count_nonzero(pe&cv2.dilate(ge.astype(np.uint8),kernel).astype(bool))/np.count_nonzero(pe)) if pe.any() else float(not ge.any())
    recall=float(np.count_nonzero(ge&cv2.dilate(pe.astype(np.uint8),kernel).astype(bool))/np.count_nonzero(ge)) if ge.any() else float(not pe.any())
    result.update({'edge_precision':precision,'edge_recall':recall,'edge_f1':2*precision*recall/(precision+recall) if precision+recall else 0.})
    return result


def main():
    out=ROOT/'results/round2_v1';cfg=js(ROOT/'config.json');split=js(out/'scene_split.json');frozen=js(out/'frozen_method.json');summary=js(out/'summary.json');prereg=js(out/'preregistration.json')
    first=ROOT.parent/'metric_scale_calibration';train=first/'cache/nyu_train_vits';baseline=PART2/'results/nyu_test_vits'
    assert sha(ROOT/'round2.py')==frozen['source_sha256']==prereg['source_sha256']
    assert sha(ROOT/'config.json')==frozen['config_sha256']==prereg['config_sha256']
    assert sha(ROOT/'PLAN.md')==prereg['plan_sha256']
    assert sha(out/'frozen_method.json')==summary['frozen_method_sha256']
    assert sha(out/'scene_split.json')==frozen['scene_split_sha256']
    assert sha(out/'validation_candidates.csv')==frozen['validation_table_sha256']
    assert sha(train/'run.json')==frozen['training_run_sha256']
    assert sha(first/'results/nyu_global_scale_v1/calibration.json')==frozen['first_round_calibration_sha256']
    assert not frozen['test_used_for_selection']
    official=loadmat(PART2/'data/splits.mat');train_ids=(official['trainNdxs'].reshape(-1)).astype(int).tolist();test_ids=(official['testNdxs'].reshape(-1)).astype(int).tolist()
    a=set(split['fit_ids']);b=set(split['validation_ids']);assert not a&b and a|b==set(train_ids) and not (a|b)&set(test_ids)
    with h5py.File(PART2/'data/nyu_depth_v2_labeled.mat','r') as data:
        scenes={i:''.join(chr(int(c)) for c in data[data['scenes'][0,i-1]][()].ravel()) for i in train_ids}
        assert not {scenes[i] for i in a}&{scenes[i] for i in b}
        ordered=sorted(set(scenes.values()),key=lambda x:hashlib.sha256((cfg['scene_seed']+'|'+x).encode()).hexdigest())
        validation_scenes=set(ordered[:max(1,int(round(len(ordered)*cfg['validation_scene_fraction'])))])
        assert sorted(i for i in train_ids if scenes[i] in validation_scenes)==split['validation_ids']
    table=rows(out/'validation_candidates.csv');assert len(table)==12
    minimum=min(float(r['absrel']) for r in table);eligible=[r for r in table if float(r['absrel'])<=minimum+cfg['selection_tolerance']]
    order={r['method']:i for i,r in enumerate(table)};complexity={'identity':0,'median':1,'absrel_scale':1,'affine':2}
    winner=min(eligible,key=lambda r:(r['filter']!='none',complexity[r['calibration']],order[r['method']]))
    assert winner['method']==frozen['selected_name']
    first_scale=js(first/'results/nyu_global_scale_v1/calibration.json')['scale'];none=cfg['filters'][0]
    recipes={'raw':({'a':1.,'b':0.},none),'round1':({'a':first_scale,'b':0.},none),
             'round2_calibration_only':(frozen['parameters'],none),'round2_filter_only':({'a':1.,'b':0.},frozen['filter']),'round2_combined':(frozen['parameters'],frozen['filter'])}
    test_rows=rows(out/'test_per_image.csv');lookup={(r['method'],int(r['matlab_id'])):r for r in test_rows};assert len(lookup)==5*654
    validation_rows=rows(out/'validation_per_image.csv');vlookup={(r['method'],int(r['matlab_id'])):r for r in validation_rows};assert len(vlookup)==12*len(b)
    fit_params=js(out/'fitting_parameters.json');refit_params=js(out/'refit_parameters.json')
    assert fit_params['_fit']['matlab_ids']==split['fit_ids'] and refit_params['_fit']['matlab_ids']==sorted(train_ids)
    assert frozen['validation_parameters']==fit_params[frozen['calibration']] and frozen['parameters']==refit_params[frozen['calibration']]
    means={name:[] for name in recipes};vmeans=[]
    with h5py.File(PART2/'data/nyu_depth_v2_labeled.mat','r') as data:
        for label,ids,directory in [('validation',split['validation_ids'],train),('test',test_ids,baseline)]:
            for n,image_id in enumerate(ids):
                file=directory/'predictions'/f'{image_id:04d}.npy';raw=np.load(file,allow_pickle=False);record=js(directory/'samples'/f'{image_id:04d}.json')
                assert raw.dtype==np.float32 and raw.shape==(480,640) and np.isfinite(raw).all() and (raw>0).all()
                assert sha(file)==record['prediction_sha256'] and record['matlab_id']==image_id
                rgb=np.asarray(data['images'][image_id-1]).transpose(2,1,0).copy();gt=np.asarray(data['depths'][image_id-1]).T.copy()
                current=recipes if label=='test' else {frozen['selected_name']:(frozen['validation_parameters'],frozen['filter'])}
                for name,(params,settings) in current.items():
                    depth=independent_transform(raw,rgb,params,settings);metrics=independent_metrics(depth,gt,cfg)
                    saved=lookup[(name,image_id)] if label=='test' else vlookup[(name,image_id)]
                    for k,value in metrics.items():np.testing.assert_allclose(value,float(saved[k]),rtol=1e-8,atol=1e-9)
                    if label=='test':means[name].append(metrics)
                    else:vmeans.append(metrics)
                if (n+1)%100==0:print(f'Independent {label} {n+1}/{len(ids)}',flush=True)
    for k in vmeans[0]:np.testing.assert_allclose(np.mean([r[k] for r in vmeans]),float(winner[k]),rtol=1e-8,atol=1e-9)
    for name,values in means.items():
        for k in values[0]:np.testing.assert_allclose(np.mean([r[k] for r in values]),summary['methods'][name][k],rtol=1e-8,atol=1e-9)
    for name in ['raw','round1']:
        historical=js((baseline if name=='raw' else first/'results/nyu_global_scale_v1')/'summary.json')
        if name=='round1':historical=historical['calibrated']
        for k in ['absrel','rmse_m','delta1']:np.testing.assert_allclose(summary['methods'][name][k],historical[k],rtol=1e-8,atol=1e-9)
    from PIL import Image
    files=list(out.rglob('*.png'))
    for p in files:
        with Image.open(p) as im:im.verify()
    result={'status':'pass','checked_utc':datetime.now(timezone.utc).isoformat(),'fit_images':len(a),'validation_images':len(b),'scene_overlap':0,'test_images':654,'test_ablations':5,
            'validation_selected_candidate_replayed':frozen['selected_name'],'decoded_pngs':len(files),'verifier_sha256':sha(Path(__file__)),
            'checks':['deterministic scene-disjoint official development split','predeclared source/config/plan hashes','12-candidate validation selection and tie break','refit parameters and input IDs','selected validation full-resolution replay','all five test rows independently recomputed including edges','original and first-round scores preserved','raw prediction hashes','PNG decoding']}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
