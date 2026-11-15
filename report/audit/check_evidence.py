"""Read-only supplemental audit of existing outputs; never reruns the models."""
from pathlib import Path
import csv
import json
import struct
import sys
import hashlib
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PART1=PROJECT/'part1/classical_stereo';PART2=PROJECT/'part2/metric_depth'
sys.path.insert(0,str(PART2));import runtime
from nyu_data import NYULabeled,load_splits

def read_json(p):return json.loads(p.read_text(encoding='utf-8'))
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def pfm(path):
    with path.open('rb') as f:
        assert f.readline().strip()==b'Pf'
        width,height=map(int,f.readline().split());scale=float(f.readline())
        v=struct.unpack(('<' if scale<0 else '>')+str(width*height)+'f',f.read())
    return np.asarray(v,np.float32).reshape(height,width)[::-1].copy()

def stereo():
    out=PART1/'results/sgbm_final';metadata=read_json(out/'scene_metrics.json');rows=[]
    for item in metadata:
        name=item['scene'];data=PART1/'data/trainingQ'/name;gt=pfm(data/'disp0GT.pfm')
        mask=cv2.imdecode(np.frombuffer((data/'mask0nocc.png').read_bytes(),np.uint8),0)
        with np.load(out/'arrays'/f'{name}.npz') as z:
            pred=z['disparity_px'];valid=z['valid_prediction'];g=np.isfinite(gt)&(gt>0);both=g&valid
            err=np.abs(pred.astype(np.float64)-gt.astype(np.float64))
            np.testing.assert_allclose(err[both].mean(),item['mae_px'],rtol=1e-8,atol=1e-8)
            nocc=g&(mask==255);occ=g&(mask==128)
            x=np.arange(gt.shape[1])[None,:];band=g&(x<item['num_disparities']);out_of_view=g&((x-gt<0)|(x-gt>gt.shape[1]-1))
            row={'scene':name,'mae_valid_px':float(err[both].mean()),'valid_fraction':float(both.sum()/g.sum()),
                 'course_bad2px_invalid_as_bad':float((g&((~valid)|(err>2))).sum()/g.sum()),
                 'quarter_bad0_5px_invalid_as_bad':float((g&((~valid)|(err>.5))).sum()/g.sum()),
                 'nonocc_mae_valid_px':float(err[nocc&valid].mean()),'nonocc_valid_fraction':float((nocc&valid).sum()/nocc.sum()),
                 'occ_valid_fraction':float((occ&valid).sum()/occ.sum()),
                 'gt_pixels_in_search_band_fraction':float(band.sum()/g.sum()),
                 'gt_geometrically_out_of_view_fraction':float(out_of_view.sum()/g.sum()),
                 'nonocc_in_search_band_pixels':int((nocc&band).sum()),
                 'valid_gt_with_unknown_mask':int((g&(mask==0)).sum())}
            rows.append(row)
    write_csv(ROOT/'stereo_diagnostics.csv',rows)
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ['scene','valid_gt_with_unknown_mask','nonocc_in_search_band_pixels']}
    summary['note']='Equal-scene macro. Supplementary thresholds at native Q resolution; not official full-resolution Middlebury scores. Search band x<ndisp is algorithmic/conservative, not identical to GT correspondence out-of-view.'
    return summary

def metric_depth():
    splits=load_splits(PART2/'data/splits.mat');sets={'test':PART2/'results/nyu_test_vits','train':PROJECT/'part3/metric_scale_calibration/cache/nyu_train_vits'}
    rows=[];aggregates={};groups={}
    with NYULabeled(PART2/'data/nyu_depth_v2_labeled.mat') as dataset:
        for split,directory in sets.items():
            current=[]
            for n,index in enumerate(splits[split]):
                image_id=int(index)+1;file=directory/'predictions'/f'{image_id:04d}.npy';p=np.load(file,allow_pickle=False)
                record=read_json(directory/'samples'/f'{image_id:04d}.json')
                assert hashlib.sha256(file.read_bytes()).hexdigest()==record['prediction_sha256']
                _,g=dataset.read(index);mask=np.zeros(g.shape,bool);mask[45:471,41:601]=True;mask&=np.isfinite(g)&(g>.001)&(g<10)
                ratios=p[mask].astype(np.float64)/g[mask].astype(np.float64)
                rel=np.abs(np.clip(p,.001,10).astype(np.float64)-g.astype(np.float64))/np.maximum(g.astype(np.float64),1e-12)
                edge=np.zeros(g.shape,bool)
                for axis in [0,1]:
                    if axis==1:
                        v=mask[:,1:]&mask[:,:-1]&(np.maximum(g[:,1:]/np.maximum(g[:,:-1],1e-12),g[:,:-1]/np.maximum(g[:,1:],1e-12))>1.05)
                        edge[:,1:]|=v;edge[:,:-1]|=v
                    else:
                        v=mask[1:,:]&mask[:-1,:]&(np.maximum(g[1:,:]/np.maximum(g[:-1,:],1e-12),g[:-1,:]/np.maximum(g[1:,:],1e-12))>1.05)
                        edge[1:,:]|=v;edge[:-1,:]|=v
                band=cv2.dilate(edge.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&mask;interior=mask&~band
                label=''.join(chr(int(c)) for c in dataset.file[dataset.file['sceneTypes'][0,index]][()].ravel())
                row={'split':split,'matlab_id':image_id,'scene_type':label,'median_raw_pred_gt_ratio':float(np.median(ratios)),
                     'absrel':record['absrel'],'boundary_band_fraction':float(band.sum()/mask.sum()),
                     'boundary_band_absrel':float(rel[band].mean()) if band.any() else None,
                     'non_boundary_absrel':float(rel[interior].mean()) if interior.any() else None,
                     'raw_over_10m_pixels':int((mask&(p>10)).sum()),'raw_below_0_001m_pixels':int((mask&(p<.001)).sum()),'valid_gt_pixels':int(mask.sum())}
                rows.append(row);current.append(row)
                groups.setdefault((split,label),[]).append(row)
                if (n+1)%200==0:print(f'Audit {split}: {n+1}/{len(splits[split])}',flush=True)
            v=np.array([r['median_raw_pred_gt_ratio'] for r in current])
            aggregates[split]={'images':len(current),'median_per_image_pred_gt_ratio':float(np.median(v)),
                'ratio_above_1_1_images':int((v>1.1).sum()),'ratio_below_0_9_images':int((v<.9).sum()),
                'ratio_above_1_images':int((v>1).sum()),'ratio_below_1_images':int((v<1).sum()),
                'mean_boundary_band_absrel':float(np.mean([r['boundary_band_absrel'] for r in current if r['boundary_band_absrel'] is not None])),
                'mean_non_boundary_absrel':float(np.mean([r['non_boundary_absrel'] for r in current if r['non_boundary_absrel'] is not None])),
                'mean_boundary_band_fraction':float(np.mean([r['boundary_band_fraction'] for r in current]))}
    write_csv(ROOT/'nyu_signed_bias_and_boundaries.csv',rows)
    table=[{'split':split,'scene_type':label,'images':len(items),'mean_absrel':float(np.mean([r['absrel'] for r in items])),'median_image_ratio':float(np.median([r['median_raw_pred_gt_ratio'] for r in items]))} for (split,label),items in sorted(groups.items())]
    write_csv(ROOT/'nyu_scene_type_summary.csv',table)
    aggregates['nyu88']=next(r for r in rows if r['split']=='test' and r['matlab_id']==88)
    aggregates['boundary_definition']='GT adjacent ratio>1.05, mark both sides, dilate with 5x5 square (2px each direction), intersect course mask; descriptive only, no tuning/replacement of main evaluation.'
    return aggregates

if __name__=='__main__':
    result={'stereo':stereo(),'nyu':metric_depth(),'source':'Existing full raw predictions only; no inference or original result modification.'}
    (ROOT/'evidence.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
