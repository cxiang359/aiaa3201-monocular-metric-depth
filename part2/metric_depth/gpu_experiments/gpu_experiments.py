"""Pinned UniDepth GPU resolution study with train-only selection and full diagnostics."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT if (ROOT/'protocol.py').exists() else ROOT.parent
sys.path.insert(0,str(SOURCE));import runtime
import numpy as np
from nyu_data import NYULabeled,load_splits
from protocol import evaluate_depth,course_mask,resize_prediction

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf-8');temp.replace(path)
def csv_write(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)

def parse_level(value):
    if value=='default':return None
    try:number=int(value)
    except ValueError:raise ValueError('Level must be default or an integer 0-9')
    if number not in range(10):raise ValueError('Level must be default or 0-9')
    return number

def upstream_revision(path):
    if (path/'.git').exists():
        return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    marker=path/'UPSTREAM_COMMIT'
    manifest=path/'UPSTREAM_SHA256.json'
    if not marker.is_file() or not manifest.is_file():raise ValueError('Upstream source has neither Git metadata nor an offline source manifest')
    for name,expected in js(manifest).items():
        file=(path/name).resolve()
        if not file.is_relative_to(path.resolve()) or not file.is_file() or sha(file)!=expected:raise ValueError('Offline upstream source checksum failed: '+name)
    return marker.read_text(encoding='utf-8').strip()

def diagnostics(pred,gt):
    import cv2
    mask=course_mask(gt);p=pred[mask].astype(np.float64);g=gt[mask].astype(np.float64)
    if not (p>0).all():raise ValueError('Nonpositive raw prediction')
    edge=np.zeros(gt.shape,bool)
    good=np.isfinite(gt)&(gt>.001)&(gt<10)
    for axis in [0,1]:
        if axis==1:
            a=gt[:,1:];b=gt[:,:-1];valid=mask[:,1:]&mask[:,:-1]
            jump=valid&(np.maximum(a/np.maximum(b,1e-12),b/np.maximum(a,1e-12))>1.05)
            edge[:,1:]|=jump;edge[:,:-1]|=jump
        else:
            a=gt[1:,:];b=gt[:-1,:];valid=mask[1:,:]&mask[:-1,:]
            jump=valid&(np.maximum(a/np.maximum(b,1e-12),b/np.maximum(a,1e-12))>1.05)
            edge[1:,:]|=jump;edge[:-1,:]|=jump
    band=cv2.dilate(edge.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&mask
    inside=mask&~band
    error=np.abs(np.clip(pred,.001,10).astype(np.float64)-gt.astype(np.float64))/np.maximum(gt.astype(np.float64),1e-12)
    return {'median_raw_pred_gt_ratio':float(np.median(p/g)),'image_gt_over_raw_pred_median':float(np.median(g/p)),
            'raw_over_10m_pixels':int((p>10).sum()),'raw_below_0_001m_pixels':int((p<.001).sum()),
            'boundary_band_fraction':float(band.sum()/mask.sum()),
            'boundary_band_absrel':float(error[band].mean()) if band.any() else None,
            'non_boundary_absrel':float(error[inside].mean()) if inside.any() else None}

def scene_split(data,config):
    ids=load_splits(data/'splits.mat')['train'];mapping={}
    with NYULabeled(data/'nyu_depth_v2_labeled.mat') as d:
        for i in ids:mapping[int(i)+1]=''.join(chr(int(c)) for c in d.file[d.file['scenes'][0,i]][()].ravel())
    names=sorted(set(mapping.values()),key=lambda s:hashlib.sha256((config['scene_seed']+'|'+s).encode()).hexdigest())
    val=set(names[:max(1,round(len(names)*config['validation_scene_fraction']))])
    return {'fitting_ids':sorted(i for i,s in mapping.items() if s not in val),'validation_ids':sorted(i for i,s in mapping.items() if s in val),
            'validation_scenes':sorted(val),'fitting_scene_count':len(names)-len(val),'validation_scene_count':len(val)}

class Model:
    def __init__(self,args,level):
        sys.path.insert(0,str(args.upstream.resolve()))
        os.environ.setdefault('WANDB_MODE','disabled');os.environ.setdefault('HF_HUB_OFFLINE','1')
        import torch
        from unidepth.models import UniDepthV2
        self.torch=torch
        torch.set_num_threads(args.threads)
        self.device=torch.device(args.device)
        if self.device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: no CPU fallback. Check environment before the run.')
        self.model=UniDepthV2.from_pretrained(str(args.weights.resolve()),config=js(args.weights/'config.json'),local_files_only=True,strict=True,map_location='cpu')
        self.model.eval().to(self.device)
        number=parse_level(level)
        if number is None:
            if hasattr(self.model,'resolution_level'):delattr(self.model,'resolution_level')
        else:self.model.resolution_level=number
        self.shape=None
        self.model.pixel_encoder.register_forward_pre_hook(self.hook)
        self.info={'device':str(self.device),'gpu':torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else None,
            'torch':str(torch.__version__),'cuda_runtime':torch.version.cuda,'precision':'official CUDA FP16 autocast' if self.device.type=='cuda' else 'CPU FP32',
            'level':level,'threads':args.threads,'platform':platform.platform(),'python':platform.python_version(),
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'cuda_tf32_matmul':bool(torch.backends.cuda.matmul.allow_tf32),
            'timing':'synchronized model.infer including H2D/preprocess/forward/postprocess; excludes depth/metadata D2H extraction, I/O, metrics and figures',
            'memory':'PyTorch peak allocated and reserved include resident model tensors; not nvidia-smi total process/context memory'}
    def hook(self,module,inputs):self.shape=list(inputs[0].shape)
    def infer(self,rgb):
        t=self.torch;x=t.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1)
        cuda=self.device.type=='cuda'
        if cuda:t.cuda.synchronize(self.device);t.cuda.reset_peak_memory_stats(self.device)
        start=time.perf_counter()
        with t.inference_mode():output=self.model.infer(x)
        if cuda:t.cuda.synchronize(self.device)
        elapsed=(time.perf_counter()-start)*1000
        allocated=t.cuda.max_memory_allocated(self.device)/1024**2 if cuda else None
        reserved=t.cuda.max_memory_reserved(self.device)/1024**2 if cuda else None
        depth=resize_prediction(output['depth'].detach().float().cpu().numpy().squeeze())
        if not (depth>0).all():raise ValueError('Nonpositive output depth')
        k=output['intrinsics'].detach().float().cpu().numpy().reshape(-1,3,3)[0]
        confidence=output['confidence'].detach().float().cpu().numpy().squeeze()
        if not np.isfinite(k).all() or not np.isfinite(confidence).all():raise ValueError('Invalid metadata output')
        row={'inference_ms':elapsed,'gpu_peak_allocated_mib':allocated,'gpu_peak_reserved_mib':reserved,
             'encoder_h':self.shape[-2],'encoder_w':self.shape[-1],'fx_px':float(k[0,0]),'fy_px':float(k[1,1]),'cx_px':float(k[0,2]),'cy_px':float(k[1,2]),
             'intrinsics':k.tolist(),'intrinsics_coordinate_hw':[480,640],
             'confidence_q10':float(np.quantile(confidence,.1)),'confidence_median':float(np.median(confidence)),'confidence_q90':float(np.quantile(confidence,.9))}
        return depth,row

def input_signature(args,level,split,save_predictions):
    commit=upstream_revision(args.upstream)
    config=js(ROOT/'experiment_config.json')
    if commit!=config['upstream_commit']:raise ValueError('Wrong upstream commit')
    signatures={'level':level,'split':split,'device':args.device,'threads':args.threads,'save_predictions':save_predictions,
        'config_sha256':sha(ROOT/'experiment_config.json'),'weights_sha256':sha(args.weights/'model.safetensors'),'model_config_sha256':sha(args.weights/'config.json'),
        'splits_sha256':sha(args.data/'splits.mat'),'dataset_bytes':(args.data/'nyu_depth_v2_labeled.mat').stat().st_size,
        'dataset_mtime_ns':(args.data/'nyu_depth_v2_labeled.mat').stat().st_mtime_ns,'upstream_commit':commit,
        'source_sha256':{str(p.name):sha(p) for p in [Path(__file__),SOURCE/'protocol.py',SOURCE/'nyu_data.py',SOURCE/'runtime.py']}}
    import torch
    signatures.update({'torch':str(torch.__version__),'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if args.device=='cuda' and torch.cuda.is_available() else None})
    return signatures

def aggregate(rows,validation_ids):
    metrics=['absrel','rmse_m','delta1','inference_ms','median_raw_pred_gt_ratio','boundary_band_absrel','non_boundary_absrel']
    def avg(rs):return {k:float(np.mean([r[k] for r in rs if r[k] is not None])) for k in metrics}
    result={'all':avg(rows),'images_evaluated':len(rows),'encoder_h':rows[0]['encoder_h'],'encoder_w':rows[0]['encoder_w'],
        'peak_gpu_allocated_mib':max(r['gpu_peak_allocated_mib'] or 0 for r in rows) if rows[0]['gpu_peak_allocated_mib'] is not None else None,
        'peak_gpu_reserved_mib':max(r['gpu_peak_reserved_mib'] or 0 for r in rows) if rows[0]['gpu_peak_reserved_mib'] is not None else None}
    val=[r for r in rows if r['matlab_id'] in validation_ids]
    if val:result['validation']=avg(val);result['validation_images']=len(val)
    ratios=np.array([r['median_raw_pred_gt_ratio'] for r in rows]);result['signed_bias']={'median_of_image_medians':float(np.median(ratios)),'above_1_1':int((ratios>1.1).sum()),'below_0_9':int((ratios<.9).sum())}
    fxs=np.array([r['fx_px'] for r in rows])/js(ROOT/'experiment_config.json')['reference_rgb_fx_px']
    result['focal_scale_correlation']=float(np.corrcoef(fxs,ratios)[0,1]) if np.std(fxs)>0 and np.std(ratios)>0 else None
    result['focal_correlation_note']='Descriptive correlation only, not evidence of focal error causing depth error; reference assumes RGB 480x640 calibration.'
    return result

def run(args,level,split,out,save_predictions=False):
    config=js(ROOT/'experiment_config.json');indices=load_splits(args.data/'splits.mat')[split]
    out.mkdir(parents=True,exist_ok=True);(out/'samples').mkdir(exist_ok=True)
    if save_predictions:(out/'predictions').mkdir(exist_ok=True)
    signature=input_signature(args,level,split,save_predictions)
    if (out/'run.json').exists():
        meta=js(out/'run.json')
        if meta['signature']!=signature:raise ValueError('Cannot mix source/data/model/device or save modes in one run. Choose a new output root.')
        if meta['status']=='complete':
            for index in indices:
                cached=js(out/'samples'/f'{int(index)+1:04d}.json')
                if cached['zero_based_index']!=int(index):raise ValueError('Completed cache ID mismatch')
                if save_predictions and sha(out/'predictions'/f'{int(index)+1:04d}.npy')!=cached['prediction_sha256']:raise ValueError('Completed cache hash mismatch')
            print(f'Verified complete cache: {out}',flush=True)
            return js(out/'summary.json')
    else:meta={'status':'running','created_utc':datetime.now(timezone.utc).isoformat(),'signature':signature,'expected_images':len(indices),'split':split}
    # Inspect the hardware again after initialization, even when resuming.
    model=Model(args,level);meta['model']=model.info;write(out/'run.json',meta)
    rows=[];new=0
    with NYULabeled(args.data/'nyu_depth_v2_labeled.mat') as dataset:
        rgb,_=dataset.read(indices[0])
        for _ in range(config['warmup_images']):model.infer(rgb)
        for index in indices:
            image_id=int(index)+1;record=out/'samples'/f'{image_id:04d}.json';prediction=out/'predictions'/f'{image_id:04d}.npy'
            if record.exists():
                row=js(record)
                if row['matlab_id']!=image_id or row['zero_based_index']!=int(index):raise ValueError('Record ID mismatch')
                if save_predictions and (not prediction.exists() or sha(prediction)!=row['prediction_sha256']):raise ValueError('Cached prediction missing/corrupt')
                rows.append(row);continue
            rgb,gt=dataset.read(index);depth,resources=model.infer(rgb)
            scene_type=''.join(chr(int(c)) for c in dataset.file[dataset.file['sceneTypes'][0,index]][()].ravel())
            row={'matlab_id':image_id,'zero_based_index':int(index),'scene_type':scene_type,**evaluate_depth(depth,gt),**diagnostics(depth,gt),**resources}
            if save_predictions:
                temp=prediction.with_suffix('.tmp')
                with temp.open('wb') as f:np.save(f,depth)
                temp.replace(prediction);row['prediction_sha256']=sha(prediction)
            write(record,row);rows.append(row);new+=1
            if len(rows)%25==0 or new==1:
                message=f'{split} level={level}: {len(rows)}/{len(indices)}, ID={image_id}, {row["inference_ms"]:.1f}ms, AbsRel={row["absrel"]:.4f}'
                print(message,flush=True)
                with (out/'progress.log').open('a',encoding='utf-8') as f:f.write(message+'\n')
            if args.limit and new>=args.limit:break
    split_info=scene_split(args.data,config) if split=='train' else {'validation_ids':[]}
    summary=aggregate(rows,set(split_info['validation_ids']));summary.update({'status':'complete' if len(rows)==len(indices) else 'partial','level':level,'split':split})
    write(out/'summary.json',summary);csv_write(out/'metrics.csv',[{k:v for k,v in r.items() if k not in ['intrinsics','intrinsics_coordinate_hw']} for r in rows])
    meta.update({'status':summary['status'],'images_evaluated':len(rows),'model':model.info,'finished_utc':datetime.now(timezone.utc).isoformat()});write(out/'run.json',meta)
    del model
    import gc;gc.collect()
    if args.device=='cuda':
        import torch;torch.cuda.empty_cache()
    return summary

def sweep(args):
    config=js(ROOT/'experiment_config.json');args.output.mkdir(parents=True,exist_ok=True)
    split_info=scene_split(args.data,config);write(args.output/'development_scene_split.json',split_info)
    summaries=[]
    for level in config['levels']:
        summaries.append(run(args,level,'train',args.output/f'dev_{level}',False))
    if any(s['status']!='complete' for s in summaries):print('Partial development sweep: no level selected.',flush=True);return
    table=[{'level':s['level'],'all_train_absrel':s['all']['absrel'],'validation_absrel':s['validation']['absrel'],'validation_delta1':s['validation']['delta1'],
        'mean_inference_ms':s['all']['inference_ms'],'peak_gpu_allocated_mib':s['peak_gpu_allocated_mib'],'encoder_h':s['encoder_h'],'encoder_w':s['encoder_w']} for s in summaries]
    csv_write(args.output/'resolution_comparison.csv',table)
    best=min(r['validation_absrel'] for r in table)
    choices=[r for r in table if r['validation_absrel']<=best+config['selection_tolerance']]
    selected=min(choices,key=lambda r:r['encoder_h']*r['encoder_w'])
    selection={'status':'frozen','selected_level':selected['level'],'selected_by':'scene-held-out official-development AbsRel only','test_used_for_selection':False,
        'created_utc':datetime.now(timezone.utc).isoformat(),'config_sha256':sha(ROOT/'experiment_config.json'),'source_sha256':sha(Path(__file__)),
        'scene_split_sha256':sha(args.output/'development_scene_split.json'),'development_run_sha256':{s['level']:sha(args.output/f'dev_{s["level"]}'/'run.json') for s in summaries}}
    if (args.output/'selection.json').exists() and js(args.output/'selection.json')['selected_level']!=selection['selected_level']:raise ValueError('A different level was already frozen')
    if not (args.output/'selection.json').exists():write(args.output/'selection.json',selection)
    print('Frozen level: '+selected['level'],flush=True)

def final(args):
    selection=js(args.output/'selection.json')
    if selection['source_sha256']!=sha(Path(__file__)) or selection['config_sha256']!=sha(ROOT/'experiment_config.json'):raise ValueError('Source/config changed after selection')
    level=selection['selected_level'];train=args.output/'selected_train';test=args.output/'selected_test'
    trained=run(args,level,'train',train,True)
    if trained['status']!='complete':print('Partial final development run; no test evaluation.',flush=True);return
    ids=load_splits(args.data/'splits.mat')['train'];rows=[js(train/'samples'/f'{int(i)+1:04d}.json') for i in ids]
    scale=float(np.median([r['image_gt_over_raw_pred_median'] for r in rows]))
    calibration={'scale':scale,'fit_split':'train','fit_images':795,'fit_ids':(ids+1).astype(int).tolist(),'selected_level':level,
        'fit_rule':'median_of_per_image_median_gt_over_raw_prediction','selection_sha256':sha(args.output/'selection.json'),'training_run_sha256':sha(train/'run.json')}
    if (args.output/'calibration.json').exists():
        if js(args.output/'calibration.json')!=calibration:raise ValueError('Frozen calibration inputs changed')
    else:write(args.output/'calibration.json',calibration)
    result=run(args,level,'test',test,True)
    if result['status']!='complete':print('Partial final test; resume final with the same configuration.',flush=True);return
    pairs=[]
    with NYULabeled(args.data/'nyu_depth_v2_labeled.mat') as dataset:
        for index in load_splits(args.data/'splits.mat')['test']:
            image_id=int(index)+1;p=np.load(test/'predictions'/f'{image_id:04d}.npy');_,g=dataset.read(index)
            raw=evaluate_depth(p,g);corrected=evaluate_depth(p*np.float32(scale),g)
            pairs.append({'matlab_id':image_id,**{f'raw_{k}':raw[k] for k in ['absrel','rmse_m','delta1']},**{f'calibrated_{k}':corrected[k] for k in ['absrel','rmse_m','delta1']}})
    csv_write(args.output/'calibration_per_image.csv',pairs)
    table=[{'method':label,'level':level,'scale':1. if label=='raw' else scale,**{k:float(np.mean([r[f'{label}_{k}'] for r in pairs])) for k in ['absrel','rmse_m','delta1']}} for label in ['raw','calibrated']]
    csv_write(args.output/'final_comparison.csv',table);write(args.output/'final_summary.json',{'status':'complete','selection':selection,'calibration':calibration,'methods':table,'raw_test_resources':result,
        'note':'New GPU/precision/resolution baseline; not mixed with old CPU results or round-2 affine/filter parameters.'})
    print(json.dumps(table,indent=2),flush=True)

def check(args):
    import torch
    parent=args.output.resolve()
    while not parent.exists():parent=parent.parent
    free=shutil.disk_usage(parent).free/1024**3
    info={'output':str(args.output.resolve()),'output_free_gib':free,'required_free_gib':args.min_free_gib,'torch':str(torch.__version__),'cuda_available':torch.cuda.is_available(),
          'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'python':sys.executable,'data':str(args.data),'weights':str(args.weights)}
    try:info['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu','--format=csv'],text=True).strip()
    except (FileNotFoundError,subprocess.CalledProcessError):info['nvidia_smi']=None
    print(json.dumps(info,indent=2),flush=True)
    if free<args.min_free_gib:raise RuntimeError('Insufficient output disk space. Do not install/download to a full filesystem; choose another writable volume or ask administrator to free space.')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use a CUDA environment, no silent CPU fallback')
    manifest=js(ROOT/'asset_manifest.json')
    for item in manifest:
        path=(args.data/item['name']) if item['kind']=='data' else (args.weights/item['name'])
        if not path.is_file():raise FileNotFoundError(f'Asset missing: {path}')
        if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError(f'Asset checksum mismatch: {path}')
    commit=upstream_revision(args.upstream)
    if commit!=js(ROOT/'experiment_config.json')['upstream_commit']:raise ValueError('Wrong source revision')
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/'preflight.json',info);print('GPU, asset hashes, source revision and free disk checked.',flush=True)

def assets(args):
    import urllib.request
    for item in js(ROOT/'asset_manifest.json'):
        target=(args.data/item['name']) if item['kind']=='data' else (args.weights/item['name']);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.stat().st_size!=item['bytes'] or sha(target)!=item['sha256']:raise ValueError(f'Existing asset does not match pinned baseline: {target}')
            print('Verified existing '+str(target),flush=True);continue
        needed=item['bytes']+512*1024**2
        if shutil.disk_usage(target.parent).free<needed:raise RuntimeError(f'Not enough space to download {target}; use --data/--weights on a different volume')
        partial=target.with_suffix(target.suffix+'.partial');offset=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(item['url'],headers={'Range':f'bytes={offset}-'} if offset else {})
        with urllib.request.urlopen(request,timeout=90) as response:
            append=offset>0 and response.status==206
            with partial.open('ab' if append else 'wb') as f:
                for block in iter(lambda:response.read(1024*1024),b''):f.write(block)
        if partial.stat().st_size!=item['bytes'] or sha(partial)!=item['sha256']:raise ValueError('Incomplete/incorrect pinned download; retain partial and inspect before resuming')
        partial.replace(target);print('Downloaded and verified '+str(target),flush=True)

def export(args):
    target=args.output.parent/(args.output.name+'_small_results.tar.gz')
    with tarfile.open(target,'w:gz') as archive:
        for p in sorted(args.output.rglob('*')):
            if p.is_file() and 'predictions' not in p.relative_to(args.output).parts:archive.add(p,arcname=str(p.relative_to(args.output)))
    print(str(target.resolve()),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['check','assets','smoke','sweep','final','export'])
    p.add_argument('--data',type=Path,default=SOURCE/'data');p.add_argument('--weights',type=Path,default=SOURCE/'weights/unidepth-v2-vits14')
    p.add_argument('--upstream',type=Path,default=SOURCE/'vendor/UniDepth');p.add_argument('--output',type=Path,default=ROOT/'results/nyu_gpu_resolution_v1')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--threads',type=int,default=8)
    p.add_argument('--limit',type=int,default=0,help='Maximum NEW images per stage, for smoke/partial runs only')
    p.add_argument('--level',default='default');p.add_argument('--min-free-gib',type=float,default=4.)
    args=p.parse_args();parse_level(args.level)
    if args.threads<1 or args.limit<0 or args.min_free_gib<0:p.error('Invalid numeric option')
    if args.command=='check':check(args)
    elif args.command=='assets':assets(args)
    elif args.command=='smoke':
        if not args.limit:args.limit=2
        run(args,args.level,'train',args.output/'smoke',True)
    elif args.command=='sweep':sweep(args)
    elif args.command=='final':final(args)
    elif args.command=='export':export(args)

if __name__=='__main__':main()
