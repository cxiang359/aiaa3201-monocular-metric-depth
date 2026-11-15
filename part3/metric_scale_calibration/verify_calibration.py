"""Independent full-data replay; does not call calibration/metric implementation."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PART2=next(p for p in [PROJECT/'part2',PROJECT/'part2/metric_depth'] if (p/'protocol.py').is_file())
sys.path.insert(0,str(PART2))
import runtime  # Dependency discovery only; no fitting or metric helpers are imported.
import h5py
from scipy.io import loadmat


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main(args):
    out=args.output;cal=js(out/'calibration.json');summary=js(out/'summary.json')
    assert cal['status']=='frozen' and not cal['test_data_used_for_fitting'] and cal['fit_split']=='train'
    assert cal['source_sha256']==sha(ROOT/'calibrate.py') and cal['config_sha256']==sha(ROOT/'config.json')
    prereg=js(ROOT/'logs/preregistration.json')
    assert prereg['calibration_source_sha256']==cal['source_sha256']
    assert prereg['configuration_sha256']==cal['config_sha256'] and prereg['plan_sha256']==sha(ROOT.parent/'PLAN.md')
    assert summary['calibration_sha256']==sha(out/'calibration.json')
    assert cal['fit_run_sha256']==sha(args.train/'run.json') and cal['fit_table_sha256']==sha(out/'fit_per_image.csv')
    assert summary['baseline_run_sha256']==sha(args.baseline/'run.json')
    split=loadmat(args.data/'splits.mat');train=np.asarray(split['trainNdxs']).reshape(-1).astype(int)-1;test=np.asarray(split['testNdxs']).reshape(-1).astype(int)-1
    assert len(train)==795 and len(test)==654 and not set(train)&set(test)
    assert cal['fit_matlab_ids']==(train+1).tolist()
    assert js(args.train/'run.json')['signature']['indices']==train.tolist()
    assert js(args.baseline/'run.json')['signature']['indices']==test.tolist()
    for runpath in [args.train/'run.json',args.baseline/'run.json']:
        run=js(runpath);assert run['status']=='complete'
        for name,value in run['signature']['source_hashes'].items():assert sha(PART2/name)==value
    assert sha(args.data/'splits.mat')==cal['split_sha256']
    fit_rows=csv_rows(out/'fit_per_image.csv');test_rows=csv_rows(out/'per_image_comparison.csv')
    assert [int(r['matlab_id']) for r in fit_rows]==(train+1).tolist()
    assert [int(r['matlab_id']) for r in test_rows]==(test+1).tolist()
    values=[];all_scores=[]
    with h5py.File(args.data/'nyu_depth_v2_labeled.mat','r') as f:
        for split_ids,rows,directory,kind in [(train,fit_rows,args.train,'fit'),(test,test_rows,args.baseline,'test')]:
            for n,(index,row) in enumerate(zip(split_ids,rows)):
                file=directory/'predictions'/f'{index+1:04d}.npy';pred=np.load(file,allow_pickle=False)
                record=js(directory/'samples'/f'{index+1:04d}.json')
                assert sha(file)==row['prediction_sha256']==record['prediction_sha256']
                assert record['matlab_id']==index+1 and record['zero_based_index']==index
                assert pred.dtype==np.float32 and pred.shape==(480,640) and np.isfinite(pred).all() and (pred>0).all()
                gt=np.asarray(f['depths'][index]).T.astype(np.float64)
                mask=np.zeros((480,640),bool);mask[45:471,41:601]=True;mask&=np.isfinite(gt)&(gt>.001)&(gt<10)
                if kind=='fit':
                    value=float(np.quantile(gt[mask]/pred[mask].astype(np.float64),.5))
                    np.testing.assert_allclose(value,float(row['image_scale']),rtol=1e-12,atol=1e-12);values.append(value)
                else:
                    scores=[]
                    for label,array in [('baseline',pred),('calibrated',(pred*np.float32(cal['scale'])).astype(np.float32))]:
                        p=np.clip(array,.001,10).astype(np.float64)[mask];g=gt[mask]
                        metrics=[float(np.mean(np.abs(p-g)/g)),float(np.sqrt(np.mean((p-g)**2))),float(np.mean(np.maximum(p/g,g/p)<1.25))]
                        for name,value in zip(['absrel','rmse_m','delta1'],metrics):
                            np.testing.assert_allclose(value,float(row[f'{label}_{name}']),rtol=1e-10,atol=1e-12)
                            if label=='baseline':np.testing.assert_allclose(value,record[name],rtol=1e-8,atol=1e-9)
                        scores.extend(metrics)
                    all_scores.append(scores)
                if (n+1)%200==0:print(f'Independent {kind} replay {n+1}/{len(split_ids)}',flush=True)
    np.testing.assert_allclose(np.quantile(values,.5),cal['scale'],rtol=1e-12,atol=1e-12)
    means=np.mean(all_scores,axis=0)
    for label,start in [('baseline',0),('calibrated',3)]:
        for k,value in zip(['absrel','rmse_m','delta1'],means[start:start+3]):np.testing.assert_allclose(value,summary[label][k],rtol=1e-10,atol=1e-12)
    diff=np.asarray(all_scores)[:,3]-np.asarray(all_scores)[:,0]
    assert summary['absrel_improved_images']==int((diff < -1e-12).sum())
    assert summary['absrel_worsened_images']==int((diff > 1e-12).sum())
    assert summary['absrel_tied_images']==int((np.abs(diff)<=1e-12).sum())
    import cv2
    from PIL import Image
    pngs=list(out.rglob('*.png'))
    for file in pngs:
        with Image.open(file) as image:image.verify()
    demo=js(out/'demo/manifest.json')
    video=out/'demo/metric_blur_demo.mp4';assert sha(video)==demo['video_sha256']
    cap=cv2.VideoCapture(str(video));count=0
    while True:
        ok,_=cap.read()
        if not ok:break
        count+=1
    cap.release();assert count==demo['video_frames_decoded']
    # Check application pixels against a direct independent fixed-rule reconstruction.
    cfg=js(ROOT/'config.json')['demo']
    with h5py.File(args.data/'nyu_depth_v2_labeled.mat','r') as f:
        for image_id in demo['ids']:
            rgb=np.asarray(f['images'][image_id-1]).transpose(2,1,0).copy()
            raw=np.load(args.baseline/'predictions'/f'{image_id:04d}.npy')
            blurred=cv2.GaussianBlur(rgb,(0,0),cfg['gaussian_sigma_px'])
            for tag,depth in [('before',raw),('after',raw*np.float32(cal['scale']))]:
                alpha=np.clip((depth-cfg['focus_limit_m'])/cfg['transition_m'],0,1).astype(np.float32)
                expected=np.clip(np.rint(rgb.astype(np.float32)*(1-alpha[...,None])+blurred*alpha[...,None]),0,255).astype(np.uint8)
                np.testing.assert_array_equal(np.asarray(Image.open(out/'demo'/f'nyu_{image_id:04d}_{tag}.png')),expected)
    result={'status':'pass','checked_utc':datetime.now(timezone.utc).isoformat(),'train_images_checked':795,'test_images_checked':654,'scale_independently_recovered':float(np.quantile(values,.5)),
            'decoded_pngs':len(pngs),'decoded_demo_frames':count,'verifier_sha256':sha(Path(__file__)),
            'checks':['official IDs and disjointness','train-only estimator independently recomputed','raw prediction hashes','baseline independently reproduced','both metric sets independently recomputed','paired counts','frozen calibration hash','fixed-rule application pixels','PNG and recorded Demo decoding']}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=PART2/'data');p.add_argument('--train',type=Path,default=ROOT/'cache/nyu_train_vits')
    p.add_argument('--baseline',type=Path,default=PART2/'results/nyu_test_vits');p.add_argument('--output',type=Path,default=ROOT/'results/nyu_global_scale_v1')
    main(p.parse_args())
