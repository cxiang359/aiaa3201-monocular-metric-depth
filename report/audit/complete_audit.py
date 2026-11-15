"""Supplementary experiments. Never overwrite baseline or frozen HPC results."""
from pathlib import Path
import sys, json, csv, hashlib, time, argparse, html
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PART1=PROJECT/'part1/classical_stereo'
PART2=PROJECT/'part2/metric_depth'
sys.path.insert(0,str(PART2))
import runtime
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(PART1))
import stereo
from nyu_data import NYULabeled,load_splits
from protocol import course_mask,evaluate_depth

def js(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def markdown(rows,keys):
    return '\n'.join(['| '+' | '.join(keys)+' |','|'+'|'.join(['---']*len(keys))+'|']+['| '+' | '.join(f'{r[k]:.6f}' if isinstance(r[k],float) else str(r[k]) for k in keys)+' |' for r in rows])
def edge_band(gt,valid,threshold):
    edge=np.zeros(gt.shape,np.uint8)
    for axis in (0,1):
        a,b=(gt[1:,:],gt[:-1,:]) if axis==0 else (gt[:,1:],gt[:,:-1])
        v=(valid[1:,:]&valid[:-1,:]) if axis==0 else (valid[:,1:]&valid[:,:-1])
        delta=np.zeros(a.shape,np.float64);np.subtract(a,b,out=delta,where=v)
        z=v&(np.abs(delta)>threshold)
        if axis==0: edge[1:,:]|=z;edge[:-1,:]|=z
        else: edge[:,1:]|=z;edge[:,:-1]|=z
    return cv2.dilate(edge,np.ones((5,5),np.uint8)).astype(bool)&valid
def preprocess(x,method):
    if method=='gray': return x
    if method=='localnorm21':
        a=x.astype(np.float32);m=cv2.boxFilter(a,-1,(21,21));v=np.maximum(cv2.boxFilter(a*a,-1,(21,21))-m*m,0)
        return np.clip(127+32*(a-m)/np.maximum(np.sqrt(v),5),0,255).astype(np.uint8)
    pad=np.pad(x,2,mode='reflect');rank=np.zeros(x.shape,np.uint8)
    for y in range(5):
        for z in range(5):
            if (y,z)!=(2,2): rank+=(pad[y:y+x.shape[0],z:z+x.shape[1]]<x)
    return np.rint(rank.astype(np.float32)*255/24).astype(np.uint8)
def stereo_experiments():
    config=js(PART1/'config.json');cv2.setNumThreads(1)
    rows=[];boundary=[]
    variants=[('gray',u) for u in (0,5,10,15)]+[('localnorm21',10),('rank5',10)]
    for scene in stereo.EXPECTED_SCENES:
        folder=PART1/'data/trainingQ'/scene
        gt=stereo.read_pfm(folder/'disp0GT.pfm');g=np.isfinite(gt)&(gt>0)
        calib=stereo.read_calib(folder/'calib.txt');nd=int(np.ceil(calib['ndisp']/16)*16)
        left,right=[cv2.cvtColor(stereo.read_image(folder/f'im{i}.png'),cv2.COLOR_BGR2GRAY) for i in (0,1)]
        band=edge_band(gt,g,1.0)
        for method,u in variants:
            cfg={**config,'uniqueness_ratio':u};a,b=preprocess(left,method),preprocess(right,method)
            matcher=stereo.create_matcher(cfg,nd);start=time.perf_counter();raw=matcher.compute(a,b)
            elapsed=1000*(time.perf_counter()-start);pred=raw.astype(np.float32)/16;valid=stereo.prediction_valid(raw,cfg,nd)
            err=np.abs(pred.astype(np.float64)-gt);both=g&valid
            row={'scene':scene,'preprocess':method,'uniqueness':u,'mae_valid_px':float(err[both].mean()),'coverage':float(both.sum()/g.sum()),
                'bad0_5_invalid_as_bad':float((g&(~valid|(err>.5))).sum()/g.sum()),'bad2_invalid_as_bad':float((g&(~valid|(err>2))).sum()/g.sum()),'single_compute_ms_unwarmed':elapsed}
            rows.append(row)
            if method=='gray' and u==10:
                with np.load(PART1/'results/sgbm_final/arrays'/f'{scene}.npz') as old:
                    np.testing.assert_array_equal(valid,old['valid_prediction']);np.testing.assert_array_equal(pred[valid],old['disparity_px'][valid])
                for label,m in [('boundary',band),('interior',g&~band)]:
                    v=m&valid
                    boundary.append({'scene':scene,'region':label,'gt_pixels':int(m.sum()),'coverage':float(v.sum()/m.sum()),'mae_valid_px':float(err[v].mean()),'bad0_5_invalid_as_bad':float((m&(~valid|(err>.5))).sum()/m.sum())})
        print('Stereo supplementary:',scene,flush=True)
    table(ROOT/'stereo_ablation_per_scene.csv',rows);table(ROOT/'stereo_boundary_regions.csv',boundary)
    summary=[]
    for method,u in variants:
        v=[r for r in rows if r['preprocess']==method and r['uniqueness']==u]
        summary.append({'preprocess':method,'uniqueness':u,**{k:float(np.mean([r[k] for r in v])) for k in ['mae_valid_px','coverage','bad0_5_invalid_as_bad','bad2_invalid_as_bad']}})
    table(ROOT/'stereo_ablation_summary.csv',summary)
    fig,ax=plt.subplots(figsize=(6,4))
    for r in summary:
        ax.scatter(r['coverage']*100,r['mae_valid_px']);ax.annotate(f"{r['preprocess']}, u={r['uniqueness']}",(r['coverage']*100,r['mae_valid_px']),fontsize=8)
    ax.set(xlabel='Coverage (%)',ylabel='MAE on valid predictions (Q pixels)',title='Stereo: error / coverage tradeoff');fig.tight_layout();fig.savefig(ROOT/'stereo_tradeoff.png',dpi=160);plt.close(fig)
    return summary
def failure_groups():
    gpu=PART2/'results/nyu_gpu_resolution_v1';rows=[];counts=[]
    definitions={'scale_over_10pct':'median(raw_pred/GT)>1.1','scale_under_10pct':'median(raw_pred/GT)<0.9',
        'boundary_concentration':'boundary AbsRel > 1.5 * nonboundary AbsRel','raw_over_10m_1pct':'raw>10m in more than 1% of valid GT pixels'}
    for split,folder in [('development','selected_train'),('test','selected_test')]:
        current=[]
        for f in sorted((gpu/folder/'samples').glob('*.json')):
            r=js(f);n=r['valid_pixels'];tags={'scale_over_10pct':r['median_raw_pred_gt_ratio']>1.1,'scale_under_10pct':r['median_raw_pred_gt_ratio']<.9,
                'boundary_concentration':r['boundary_band_absrel']>1.5*r['non_boundary_absrel'],'raw_over_10m_1pct':r['raw_over_10m_pixels']/n>.01}
            current.append({'split':split,'matlab_id':r['matlab_id'],'absrel':r['absrel'],**{k:int(v) for k,v in tags.items()}})
        rows.extend(current)
        for tag in definitions:
            v=[r for r in current if r[tag]]
            counts.append({'split':split,'phenomenon':tag,'images':len(v),'total_images':len(current),'mean_absrel':float(np.mean([r['absrel'] for r in v])) if v else None})
    table(ROOT/'failure_labels.csv',rows);table(ROOT/'failure_group_summary.csv',counts)
    save(ROOT/'failure_definitions.json',{'purpose':'Post-hoc descriptive, nonexclusive phenomenon labels; never used to choose model/calibration. Thresholds fixed before this supplementary count; not pre-registered before original experiment. No automatic mirror/material labels.','definitions':definitions})
    return counts
def reflection_diagnostic():
    # Appearance-only, hand-selected RGB polygons, not Mirror3D/material annotations.
    polygons=[[[251,137],[309,138],[306,310],[249,309]],[[339,146],[393,142],[388,316],[338,305]]]
    with NYULabeled(PART2/'data/nyu_depth_v2_labeled.mat') as d:
        rgb,g=d.read(468);raw=np.asarray(d.file['rawDepths'][468]).T.copy()
    pred=np.load(PART2/'results/nyu_test_vits/predictions/0469.npy');mask=course_mask(g)
    roi=np.zeros(g.shape,np.uint8);cv2.fillPoly(roi,[np.array(p,np.int32) for p in polygons],1);roi=roi.astype(bool)
    error=np.abs(np.clip(pred,.001,10)-g)/np.maximum(g,1e-12);rows=[]
    valid_raw=np.isfinite(raw)&(raw>.001)&(raw<10)
    for label,m in [('appearance_roi',mask&roi),('outside_roi',mask&~roi),('all',mask)]:
        v=m&valid_raw
        rows.append({'region':label,'pixels':int(m.sum()),'absrel_vs_filled':float(error[m].mean()),'raw_valid_fraction':float(v.sum()/m.sum()),
            'raw_filled_mae_on_raw_valid_m':float(np.abs(raw[v]-g[v]).mean()) if v.any() else None,
            'prediction_raw_mae_on_raw_valid_m':float(np.abs(np.clip(pred,.001,10)[v]-raw[v]).mean()) if v.any() else None})
    table(ROOT/'469_reflection_regions.csv',rows)
    save(ROOT/'469_roi_definition.json',{'image_id':469,'coordinate_hw':[480,640],'polygons_xy':polygons,'source':'Manual RGB appearance ROI by assistant, not official mirror mask; does not establish material or sensor correctness. No model tuning from ROI.','reference':'rawDepths is a related sensor observation, not an independent oracle; agreement/disagreement with filled depth cannot decide physical correctness.'})
    overlay=rgb.copy();overlay[roi]=(overlay[roi]*.5+np.array([255,40,40])*.5).astype(np.uint8)
    fig,axs=plt.subplots(1,4,figsize=(15,4))
    axs[0].imshow(overlay);axs[0].set_title('RGB / appearance ROI')
    axs[1].imshow(g,vmin=0,vmax=10);axs[1].set_title('Filled GT (0-10 m)')
    axs[2].imshow(np.ma.masked_where(~valid_raw,raw),vmin=0,vmax=10);axs[2].set_title('Raw sensor (missing=white)')
    axs[3].imshow(pred,vmin=0,vmax=10);axs[3].set_title('CPU raw prediction (0-10 m)')
    for ax in axs:ax.axis('off')
    fig.tight_layout();fig.savefig(ROOT/'469_reflection_diagnostic.png',dpi=160);plt.close(fig)
    return rows
def confidence_diagnostic():
    sys.path.insert(0,str(PART2/'gpu_experiments'))
    from gpu_experiments import Model
    args=argparse.Namespace(upstream=PART2/'vendor/UniDepth',weights=PART2/'weights/unidepth-v2-vits14',device='cpu',threads=8)
    model=Model(args,'0');ids=(load_splits(PART2/'data/splits.mat')['train'][:12]+1).tolist()+[88,469,517]
    rows=[];(ROOT/'full_outputs').mkdir(exist_ok=True)
    import torch
    with NYULabeled(PART2/'data/nyu_depth_v2_labeled.mat') as d:
        for image_id in ids:
            target=ROOT/'full_outputs'/f'{image_id:04d}.npz';rgb,g=d.read(image_id-1)
            if not target.exists():
                with torch.inference_mode(): out=model.model.infer(torch.from_numpy(rgb.copy()).permute(2,0,1))
                arrays={k:out[k].detach().float().cpu().numpy().squeeze() for k in ['depth','confidence','intrinsics','points']}
                np.savez_compressed(target,**arrays)
            with np.load(target) as z:
                p=z['depth'];c=z['confidence'];k=z['intrinsics'];mask=course_mask(g)
                old=(PART2/'results/nyu_test_vits' if image_id in [88,469,517] else PROJECT/'part3/metric_scale_calibration/cache/nyu_train_vits')/'predictions'/f'{image_id:04d}.npy'
                np.testing.assert_allclose(p,np.load(old),rtol=1e-5,atol=1e-5)
                assert c.shape==p.shape and np.isfinite(c).all() and k.shape==(3,3)
                # Relative log-error magnitude after per-image log centering: descriptive only, not aligned main metric.
                log=np.log(p[mask].astype(np.float64))-np.log(g[mask].astype(np.float64));e=np.abs(log-np.mean(log));v=c[mask]
                order=np.argsort(v,kind='stable');bins=np.array_split(order,10)
                for number,b in enumerate(bins):
                    rows.append({'matlab_id':image_id,'split':'test_case' if image_id in [88,469,517] else 'development_first12','confidence_decile_low_to_high':number+1,'pixels':len(b),'mean_output_value':float(v[b].mean()),'mean_centered_absolute_log_error':float(e[b].mean())})
                if image_id in [88,469,517]:
                    fig,axs=plt.subplots(1,3,figsize=(11,3.5));axs[0].imshow(rgb);axs[0].set_title(f'RGB {image_id}')
                    lo,hi=np.quantile(c[mask],[.01,.99])
                    im=axs[1].imshow(c,cmap='viridis',vmin=lo,vmax=hi);fig.colorbar(im,ax=axs[1],fraction=.045);axs[1].set_title('Confidence output (1-99% display)')
                    err=np.full(p.shape,np.nan);err[mask]=e
                    im=axs[2].imshow(err,cmap='inferno',vmin=0,vmax=.5);fig.colorbar(im,ax=axs[2],fraction=.045);axs[2].set_title('Centered absolute log error')
                    for ax in axs:ax.axis('off')
                    fig.tight_layout();fig.savefig(ROOT/f'confidence_{image_id:04d}.png',dpi=150);plt.close(fig)
            print('Full CPU outputs:',image_id,flush=True)
    table(ROOT/'confidence_deciles.csv',rows)
    save(ROOT/'confidence_run.json',{'setting':model.info,'ids':ids,'sampling':'First 12 official train IDs, plus the 3 previously reported test cases; no model/parameter selection. This small diagnostic is not a population accuracy claim.','original_cpu_prediction_match':'allclose rtol=1e-5 atol=1e-5','saved_outputs':['depth','confidence','intrinsics','points'],'no_new_performance_claim':True,'files':{p.name:sha(p) for p in sorted((ROOT/'full_outputs').glob('*.npz'))}})
    return rows

def additional_cases():
    # Display selection only. Test GT is never used to choose a model or scale.
    with (ROOT/'nyu_signed_bias_and_boundaries.csv').open(encoding='utf-8-sig') as f:
        records=[r for r in csv.DictReader(f) if r['split']=='test']
    under=min(records,key=lambda r:float(r['median_raw_pred_gt_ratio']))
    boundary=max([r for r in records if .95<float(r['median_raw_pred_gt_ratio'])<1.05],key=lambda r:float(r['boundary_band_absrel'])-float(r['non_boundary_absrel']))
    cases=[]
    with NYULabeled(PART2/'data/nyu_depth_v2_labeled.mat') as d:
        for label,r in [('scale_underestimate',under),('near_correct_global_scale_local_boundary_error',boundary)]:
            image_id=int(r['matlab_id']);rgb,g=d.read(image_id-1)
            pred=np.load(PART2/'results/nyu_test_vits/predictions'/f'{image_id:04d}.npy');mask=course_mask(g)
            rel=np.full(g.shape,np.nan);rel[mask]=np.abs(np.clip(pred[mask],.001,10)-g[mask])/g[mask]
            fig,axs=plt.subplots(1,4,figsize=(15,4))
            axs[0].imshow(rgb);axs[0].set_title(f'RGB {image_id}')
            axs[1].imshow(g,vmin=0,vmax=10);axs[1].set_title('Filled GT (0-10 m)')
            axs[2].imshow(pred,vmin=0,vmax=10);axs[2].set_title('CPU prediction (0-10 m)')
            im=axs[3].imshow(rel,vmin=0,vmax=.5,cmap='inferno');fig.colorbar(im,ax=axs[3],fraction=.045);axs[3].set_title('Abs relative error (0-0.5)')
            for ax in axs:ax.axis('off')
            fig.suptitle(f"{label} | median pred/GT={float(r['median_raw_pred_gt_ratio']):.4f} | AbsRel={float(r['absrel']):.4f}",fontsize=11)
            fig.tight_layout();fig.savefig(ROOT/f'case_{image_id:04d}.png',dpi=150);plt.close(fig)
            cases.append({'label':label,**r})
    save(ROOT/'additional_case_selection.json',{'purpose':'Retrospective CPU FP32 descriptive examples, not model tuning or new GPU predictions.','rules':{'scale_underestimate':'Minimum test per-image median raw_pred/GT','local_boundary':'Largest boundary minus nonboundary AbsRel among images whose per-image median ratio is strictly between .95 and 1.05'},'cases':cases})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--skip-confidence',action='store_true');args=p.parse_args()
    summary=stereo_experiments();groups=failure_groups();reflection=reflection_diagnostic()
    confidence=confidence_diagnostic() if not args.skip_confidence else []
    additional_cases()
    save(ROOT/'local_verification.json',{'status':'pass','stereo_variants':6,'stereo_scenes':15,'baseline_disparity_and_valid_masks_exact_match':True,'failure_labeled_images':1449,'reflection_image_id':469,'full_cpu_output_images':len(confidence)//10,'script_sha256':sha(Path(__file__))})
    print('Supplementary experiments complete.',flush=True)
