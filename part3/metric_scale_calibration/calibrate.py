"""Train-only global metric-scale fitting, paired evaluation and application Demo."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import html
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PART2 = next((p for p in [PROJECT/'part2', PROJECT/'part2/metric_depth'] if (p/'protocol.py').is_file()), None)
if PART2 is None: raise RuntimeError('Cannot find Part 2A source: part2/ or part2/metric_depth/')
sys.path.insert(0, str(PART2))
import runtime  # Initializes the exact original dependency environment.
from nyu_data import NYULabeled, load_splits
from protocol import evaluate_depth, course_mask


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def write_csv(path, rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def validate_prediction(pred):
    if pred.shape!=(480,640) or pred.dtype!=np.float32 or not np.isfinite(pred).all() or not (pred>0).all():
        raise ValueError('Expected finite positive raw float32 depth, 480x640')


def fit_image_scale(pred,gt):
    validate_prediction(pred)
    mask=course_mask(gt)
    if not mask.any(): raise ValueError('No valid fitting pixels')
    return float(np.median(np.asarray(gt,np.float64)[mask]/pred[mask].astype(np.float64)))


def global_scale(per_image_scales):
    values=np.asarray(per_image_scales,np.float64)
    if not values.size or not np.isfinite(values).all() or not (values>0).all(): raise ValueError('Invalid scales')
    return float(np.median(values))


def apply_scale(pred,scale):
    validate_prediction(pred)
    if not np.isfinite(scale) or scale<=0: raise ValueError('Invalid frozen scale')
    result=np.multiply(pred,np.float32(scale),dtype=np.float32)
    validate_prediction(result)
    return result


def background_blur(rgb,depth,settings):
    import cv2
    alpha=np.clip((depth-settings['focus_limit_m'])/settings['transition_m'],0,1).astype(np.float32)
    blurred=cv2.GaussianBlur(rgb,(0,0),settings['gaussian_sigma_px'])
    out=np.clip(np.rint(rgb.astype(np.float32)*(1-alpha[...,None])+blurred*alpha[...,None]),0,255).astype(np.uint8)
    return out,alpha


def load_prediction(directory,index):
    path=directory/'predictions'/f'{index+1:04d}.npy'
    record=read_json(directory/'samples'/f'{index+1:04d}.json')
    if record['zero_based_index']!=int(index) or record['matlab_id']!=int(index)+1 or digest(path)!=record['prediction_sha256']:
        raise ValueError(f'ID/hash mismatch: {path}')
    pred=np.load(path,allow_pickle=False);validate_prediction(pred)
    return pred,record


def validate_run(directory,split,ids):
    run=read_json(directory/'run.json')
    if run['status']!='complete' or run['split']!=split or run['images_evaluated']!=len(ids): raise ValueError('Run incomplete or wrong split')
    if run['signature']['indices']!=[int(i) for i in ids]: raise ValueError('Run IDs differ from official split')
    for filename,sha in run['signature']['source_hashes'].items():
        if digest(PART2/filename)!=sha: raise ValueError(f'Original model source changed: {filename}')
    if run['model']['device']!='cpu' or run['model']['threads']!=8 or run['model']['resolution_level']!=0: raise ValueError('Expected original CPU/8-thread/resolution-0 setup')
    if run['model'].get('encoder_shape')!=[1,3,434,574]: raise ValueError('Encoder input differs from the original baseline')
    return run


def fit(args):
    config=read_json(ROOT/'config.json')
    if (config['fit_rule']!='median_of_per_image_median_gt_over_raw_prediction'
        or config['crop']!=[45,471,41,601] or config['min_gt_m']!=.001 or config['max_gt_m']!=10
        or config['fit_expected_images']!=795 or config['evaluation_expected_images']!=654):
        raise ValueError('This implementation requires the predeclared estimator and course protocol')
    ids=load_splits(args.data/'splits.mat')['train']
    run=validate_run(args.train,'train',ids)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'calibration.json').exists():
        old=read_json(out/'calibration.json')
        if old['config_sha256']!=digest(ROOT/'config.json') or old['fit_run_sha256']!=digest(args.train/'run.json') or old['source_sha256']!=digest(Path(__file__)):
            raise ValueError('Frozen calibration inputs changed: use another output directory')
        print('Frozen calibration already exists; not refitting.',flush=True);return
    rows=[]
    with NYULabeled(args.data/'nyu_depth_v2_labeled.mat') as dataset:
        for n,index in enumerate(ids):
            pred,record=load_prediction(args.train,int(index))
            _,gt=dataset.read(index)
            rows.append({'matlab_id':int(index)+1,'image_scale':fit_image_scale(pred,gt),'prediction_sha256':record['prediction_sha256']})
            if (n+1)%100==0: print(f'Fit train-only: {n+1}/{len(ids)}',flush=True)
    scale=global_scale([r['image_scale'] for r in rows])
    write_csv(out/'fit_per_image.csv',rows)
    result={'status':'frozen','created_utc':datetime.now(timezone.utc).isoformat(),'scale':scale,
            'fit_rule':config['fit_rule'],'fit_split':'train','fit_images':len(ids),'fit_matlab_ids':[int(i)+1 for i in ids],
            'test_data_used_for_fitting':False,'raw_predictions_before_clipping':True,
            'fit_run_sha256':digest(args.train/'run.json'),'fit_table_sha256':digest(out/'fit_per_image.csv'),
            'config_sha256':digest(ROOT/'config.json'),'source_sha256':digest(Path(__file__)),
            'split_sha256':digest(args.data/'splits.mat'),'model_signature':run['signature'],
            'note':'Target-development-label calibration; not zero-shot after calibration. No candidate selection on test data.'}
    write_json(out/'calibration.json',result)
    print(f'Frozen train-only scale: {scale:.10f}',flush=True)


def evaluate(args):
    out=args.output;cal=read_json(out/'calibration.json')
    if cal['config_sha256']!=digest(ROOT/'config.json') or cal['source_sha256']!=digest(Path(__file__)):
        raise ValueError('Calibration config/source changed after freezing')
    if cal['fit_run_sha256']!=digest(args.train/'run.json') or cal['fit_table_sha256']!=digest(out/'fit_per_image.csv'):
        raise ValueError('Development evidence changed after calibration was frozen')
    splits=load_splits(args.data/'splits.mat');ids=splits['test']
    if set(cal['fit_matlab_ids']) & {int(i)+1 for i in ids}: raise ValueError('Train/test overlap')
    run=validate_run(args.baseline,'test',ids)
    for key in ['source_hashes','checkpoint_sha256','config_sha256','upstream_commit','split_sha256','resolution_level','threads','dataset_bytes','dataset_mtime_ns']:
        if run['signature'][key]!=cal['model_signature'][key]: raise ValueError(f'Baseline/development mismatch: {key}')
    rows=[];scale=cal['scale'];calibration_hash=digest(out/'calibration.json')
    with NYULabeled(args.data/'nyu_depth_v2_labeled.mat') as dataset:
        for n,index in enumerate(ids):
            pred,record=load_prediction(args.baseline,int(index));_,gt=dataset.read(index)
            # Warm up a multiplication once, then measure 5 repetitions excluding validation/I/O.
            np.multiply(pred,np.float32(scale),dtype=np.float32)
            times=[]
            for _ in range(5):
                start=time.perf_counter();corrected=np.multiply(pred,np.float32(scale),dtype=np.float32)
                times.append((time.perf_counter()-start)*1000)
            before=evaluate_depth(pred,gt);after=evaluate_depth(corrected,gt)
            for name in ['absrel','rmse_m','delta1']:
                np.testing.assert_allclose(before[name],record[name],rtol=1e-8,atol=1e-9)
            row={'matlab_id':int(index)+1,'prediction_sha256':record['prediction_sha256'],'scale_multiply_ms':float(np.median(times))}
            for key in ['absrel','rmse_m','delta1']:
                row[f'baseline_{key}']=before[key];row[f'calibrated_{key}']=after[key];row[f'change_{key}']=after[key]-before[key]
            row['valid_pixels']=before['valid_pixels'];rows.append(row)
            if (n+1)%100==0:print(f'Paired evaluation: {n+1}/{len(ids)}',flush=True)
    means={label:{name:float(np.mean([r[f'{label}_{name}'] for r in rows])) for name in ['absrel','rmse_m','delta1']} for label in ['baseline','calibrated']}
    historical=read_json(args.baseline/'summary.json')
    for key,value in means['baseline'].items():np.testing.assert_allclose(value,historical[key],rtol=1e-8,atol=1e-9)
    changes=np.array([r['change_absrel'] for r in rows]);tol=1e-12
    result={'status':'complete','images_evaluated':len(rows),'scale':scale,**means,
            'changes':{k:means['calibrated'][k]-means['baseline'][k] for k in means['baseline']},
            'absrel_relative_reduction_percent':100*(means['baseline']['absrel']-means['calibrated']['absrel'])/means['baseline']['absrel'],
            'absrel_improved_images':int((changes < -tol).sum()),'absrel_worsened_images':int((changes > tol).sum()),'absrel_tied_images':int((np.abs(changes)<=tol).sum()),
            'mean_multiply_ms':float(np.mean([r['scale_multiply_ms'] for r in rows])),
            'baseline_mean_inference_ms':historical['mean_inference_ms'],'device':'cpu','gpu_peak_memory_mb':None,
            'calibration_sha256':calibration_hash,'baseline_run_sha256':digest(args.baseline/'run.json'),
            'configuration_sha256':digest(ROOT/'config.json'),'source_sha256':digest(Path(__file__)),
            'timing_note':'CPU multiplication only; 5 repetitions per image after one warm-up; median then image average. Excludes validation, model, I/O, evaluation, report and Demo.'}
    write_csv(out/'per_image_comparison.csv',rows)
    write_csv(out/'comparison.csv',[{'method':label,'scale':1.0 if label=='baseline' else scale,**scores} for label,scores in means.items()])
    write_json(out/'summary.json',result)
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)


def report(args):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    out=args.output;s=read_json(out/'summary.json');config=read_json(ROOT/'config.json')
    if s['calibration_sha256']!=digest(out/'calibration.json'):raise ValueError('Frozen calibration changed after evaluation')
    with (out/'per_image_comparison.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    figdir=out/'figures';demodir=out/'demo';figdir.mkdir(exist_ok=True);demodir.mkdir(exist_ok=True)
    best=min(rows,key=lambda r:float(r['change_absrel']));worst=max(rows,key=lambda r:float(r['change_absrel']))
    ids=list(dict.fromkeys([*config['fixed_case_ids'],int(best['matlab_id']),int(worst['matlab_id'])]))
    lookup={int(r['matlab_id']):r for r in rows};details=[];video_frames=[]
    with NYULabeled(args.data/'nyu_depth_v2_labeled.mat') as dataset:
        for image_id in ids:
            index=image_id-1;rgb,gt=dataset.read(index);pred,_=load_prediction(args.baseline,index);corrected=apply_scale(pred,s['scale'])
            mask=course_mask(gt);errors=[]
            for d in [pred,corrected]:
                e=np.full(gt.shape,np.nan);e[mask]=np.abs(np.clip(d,.001,10)[mask]-gt[mask]);errors.append(e)
            fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
            fig.suptitle(f'NYU {image_id} | frozen scale {s["scale"]:.5f} | AbsRel {float(lookup[image_id]["baseline_absrel"]):.4f} -> {float(lookup[image_id]["calibrated_absrel"]):.4f}')
            panels=[(rgb,'RGB',None),(gt,'Filled GT (0-10 m)','depth'),(pred,'Original (0-10 m)','depth'),(corrected,'Calibrated (0-10 m)','depth'),(errors[0],'Original abs. error (0-2 m)','error'),(errors[1],'Calibrated abs. error (0-2 m)','error')]
            for ax,(array,title,kind) in zip(axes.flat,panels):
                if kind:
                    im=ax.imshow(np.ma.masked_invalid(array),cmap='viridis' if kind=='depth' else 'inferno',vmin=0,vmax=10 if kind=='depth' else 2);fig.colorbar(im,ax=ax,fraction=.04)
                else:ax.imshow(array)
                ax.set_title(title);ax.axis('off')
            fig.savefig(figdir/f'nyu_{image_id:04d}.png',dpi=110);plt.close(fig)
            details.append({'matlab_id':image_id,'selection':'fixed from Part 2A' if image_id in config['fixed_case_ids'] else 'post-hoc maximum improvement/degradation',
                'baseline_absrel':float(lookup[image_id]['baseline_absrel']),'calibrated_absrel':float(lookup[image_id]['calibrated_absrel']),
                'baseline_median_raw_pred_gt_ratio':float(np.median(pred[mask]/gt[mask])),
                'calibrated_median_raw_pred_gt_ratio':float(np.median(corrected[mask]/gt[mask]))})
            if image_id in config['fixed_case_ids']:
                before,alpha0=background_blur(rgb,pred,config['demo']);after,alpha1=background_blur(rgb,corrected,config['demo'])
                for tag,array in [('rgb',rgb),('before',before),('after',after)]:Image.fromarray(array).save(demodir/f'nyu_{image_id:04d}_{tag}.png')
                fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
                fig.suptitle(f'Fixed metric blur: alpha=clip((depth-2m)/1m,0,1), sigma=12px | NYU {image_id}')
                demo_panels=[(rgb,'RGB',None),(pred,'Original depth (0-10 m)','depth'),(corrected,'Calibrated depth (0-10 m)','depth'),(before,'Original-depth blur',None),(after,'Calibrated-depth blur',None),(np.mean(np.abs(after.astype(float)-before),axis=2),'Mean RGB difference (0-30 /255)','difference')]
                for ax,(array,title,kind) in zip(axes.flat,demo_panels):
                    if kind:
                        im=ax.imshow(array,cmap='viridis' if kind=='depth' else 'inferno',vmin=0,vmax=10 if kind=='depth' else 30);fig.colorbar(im,ax=ax,fraction=.04)
                    else:ax.imshow(array)
                    ax.set_title(title);ax.axis('off')
                fig.savefig(demodir/f'nyu_{image_id:04d}_demo.png',dpi=100);plt.close(fig)
                frame=np.concatenate([rgb,before,after],axis=1)
                header=np.zeros((64,frame.shape[1],3),np.uint8)
                for k,label in enumerate(['RGB', 'Original depth: blur beyond 2m', 'Calibrated depth: SAME blur rule']):cv2.putText(header,label,(k*640+15,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(header,f'NYU {image_id}; s={s["scale"]:.6f}; still-image application recording, not temporal inference',(15,51),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
                video_frames.append(cv2.cvtColor(np.concatenate([header,frame],axis=0),cv2.COLOR_RGB2BGR))
    video=demodir/'metric_blur_demo.mp4';fps=config['demo']['video_fps']
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,544))
    if not writer.isOpened():raise RuntimeError('Cannot create recorded application MP4')
    for frame in video_frames:
        for _ in range(fps*config['demo']['seconds_per_case']):writer.write(frame)
    writer.release()
    cap=cv2.VideoCapture(str(video));decoded=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if frame.shape[:2]!=(544,1920):raise ValueError('Unexpected Demo video size')
        decoded+=1
    cap.release()
    expected=len(video_frames)*fps*config['demo']['seconds_per_case']
    if decoded!=expected:raise ValueError(f'Demo video incomplete: {decoded}/{expected}')
    write_json(demodir/'manifest.json',{'application':'fixed metric background blur','settings':config['demo'],'ids':config['fixed_case_ids'],'recording':'still-image application slideshow; not the required rollercoaster video','video_frames_decoded':decoded,'video_fps':fps,'video_sha256':digest(video)})
    write_json(out/'case_details.json',details)
    before=np.array([float(r['baseline_absrel']) for r in rows]);after=np.array([float(r['calibrated_absrel']) for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].scatter(before,after,s=10,alpha=.6);lim=max(before.max(),after.max());axes[0].plot([0,lim],[0,lim],'k--');axes[0].set(xlabel='Original AbsRel',ylabel='Calibrated AbsRel',title='Below diagonal = improved')
    axes[1].hist(after-before,bins=40);axes[1].axvline(0,color='black');axes[1].set(xlabel='Calibrated - original AbsRel',ylabel='Images',title='Negative = improved')
    fig.savefig(figdir/'paired_changes.png',dpi=130);plt.close(fig)
    scales=[]
    with (out/'fit_per_image.csv').open(encoding='utf-8-sig') as f:scales=[float(r['image_scale']) for r in csv.DictReader(f)]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.hist(scales,bins=40);ax.axvline(1,color='black',label='Identity');ax.axvline(s['scale'],color='red',label=f'Frozen s={s["scale"]:.5f}');ax.legend();ax.set(xlabel='Development per-image scale estimate',ylabel='Images',title='795 development images; not test-fitted');fig.savefig(figdir/'development_scales.png',dpi=130);plt.close(fig)
    b=s['baseline'];c=s['calibrated'];better=c['absrel']<b['absrel']
    md=['# Part 3：全局米制尺度校准实验','',f'状态：795 张开发图拟合完成，654 张测试图配对评价完成。固定倍率 **s={s["scale"]:.8f}**。','',
        '## 方法与公平性','', '每张开发图在课程有效区域计算 median(GT/raw_pred)，再对 795 个逐图倍率取中位数。只采用这一预先固定的规则，没有根据测试分数选倍率。校准后是使用目标开发标签的适配结果；原始 baseline 仍保持未经校准。',
        '','评价采用 480×640、crop [45:471,41:601]、0.001<GT<10、倍率应用后再 clip、逐图指标等权平均。','',
        '| 方法 | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |','| --- | ---: | ---: | ---: |',
        f'| 原始 UniDepthV2，s=1 | {b["absrel"]:.6f} | {b["rmse_m"]:.6f} | {b["delta1"]:.4%} |',
        f'| 全局校准，s={s["scale"]:.6f} | {c["absrel"]:.6f} | {c["rmse_m"]:.6f} | {c["delta1"]:.4%} |','',
        f'AbsRel 相对降低 **{s["absrel_relative_reduction_percent"]:.3f}%**（负数表示退化）。按逐图 AbsRel：**{s["absrel_improved_images"]} 张改善、{s["absrel_worsened_images"]} 张退化、{s["absrel_tied_images"]} 张持平**。',
        '',f'主指标总体{"改善" if better else "未改善"}。这只说明本次固定规则在当前模型、数据和分辨率设置的效果，不代表每张图都改善，也不代表所有校准方案的结论。','',
        '![开发集倍率分布](figures/development_scales.png)','![逐图变化](figures/paired_changes.png)','',
        '## 案例分析','', '下列固定案例沿用 Part 2A 的第一张、中位附近和三个困难图；额外最大改善/退化图为事后诊断，不用于调参。深度固定显示 0–10m，误差固定 0–2m；超出上限颜色饱和。误差图外围未评价区域不可视为零误差。','']
    labels={1:'房间：观察整体布局与已有较好结果是否保留。',1102:'普通案例：观察床、椅子和书架附近的距离及轮廓。',88:'书店：原预测存在大范围高估，观察固定倍率是否足够缓解；不能据此单独改倍率。',469:'书房：反射外观区域的深度解释仍可能与 filled GT 不同；没有分离模型和真值的误差。',517:'卧室：近处书堆、书架、椅子边缘仍可能有局部错误；统一倍率不会恢复缺失结构。'}
    for d in details:
        i=d['matlab_id'];md += [f'### NYU {i}','',labels.get(i,'事后选取的变化极值案例，只作解释。'),'',
            f'AbsRel：{d["baseline_absrel"]:.6f} → {d["calibrated_absrel"]:.6f}；原始预测/真值中位比：{d["baseline_median_raw_pred_gt_ratio"]:.4f} → {d["calibrated_median_raw_pred_gt_ratio"]:.4f}。这是事后描述，未用测试真值调整倍率。','',f'![NYU {i}](figures/nyu_{i:04d}.png)','']
    md += ['## 固定米制应用 Demo','', '背景虚化 alpha=clip((depth−2m)/1m,0,1)，Gaussian sigma=12px。两边参数完全相同，不逐图归一化，不读 GT 决定应用。应用差异不等同于准确性改善；局部深度错误可能让前景误模糊。此方法只是简单图像混合，存在边缘渗色，不宣称物理正确景深。','']
    for i in config['fixed_case_ids']:md += [f'![NYU {i} 应用](demo/nyu_{i:04d}_demo.png)','']
    md += ['录像：demo/metric_blur_demo.mp4，是静态图片应用的录制，不是视频时序模型。depth_demo_part3.zip 只包含本部分应用，不是小组最终完整提交包。','',
        '## 效率与限制','',f'原 baseline CPU 推理均值 {s["baseline_mean_inference_ms"]:.2f} ms/图；额外倍率乘法均值 {s["mean_multiply_ms"]:.4f} ms/图（每图预热一次、5 次重复中位数，不含校验/读写/评价/绘图）。CPU 峰值 GPU 显存 N/A。',
        '', '统一正倍率保持原始深度的空间排序，不会自行恢复细结构或纠正边界形状。全局倍率只能处理共性的尺度偏差，逐场景误差仍可能不同。开发集尺度分布与逐图退化情况用于解释这一局限。',
        '', '选题前已查看 Part 2A 测试案例，因此不宣称全流程盲测；参数仍严格只由开发集确定。没有改变原模型预处理、测试掩码或选出测试最优倍率。',
        '', '## 记录','', '- calibration.json：冻结倍率及开发来源。','- comparison.csv / per_image_comparison.csv：消融与逐图结果。','- verification.json：独立核验结果（由核验程序生成）。','- [运行说明](../../README.md)：复现方式。']
    text='\n'.join(md);(out/'REPORT.md').write_text(text,encoding='utf-8')
    import mistune
    class Embedded(mistune.HTMLRenderer):
        def image(self,text,url,title=None):
            return '<img alt="'+html.escape(text)+'" src="data:image/png;base64,'+base64.b64encode((out/url).read_bytes()).decode()+'">'
    body=mistune.create_markdown(renderer=Embedded(escape=True),plugins=['table'])(text)
    (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>Part 3 results</title><style>body{max-width:1200px;margin:28px auto;padding:0 22px;font:16px/1.8 Segoe UI,Microsoft YaHei,sans-serif;color:#173047}img{width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd8e1;padding:8px}</style>'+body,encoding='utf-8')
    with zipfile.ZipFile(out/'depth_demo_part3.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(demodir.iterdir()):z.write(path,'part3_demo/'+path.name)
    print('Report, case figures, recorded Demo and Part-3-only ZIP generated.',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['fit','evaluate','report','all'])
    p.add_argument('--data',type=Path,default=PART2/'data')
    p.add_argument('--train',type=Path,default=ROOT/'cache/nyu_train_vits')
    p.add_argument('--baseline',type=Path,default=PART2/'results/nyu_test_vits')
    p.add_argument('--output',type=Path,default=ROOT/'results/nyu_global_scale_v1')
    return p


if __name__=='__main__':
    args=parser().parse_args()
    if args.command in ['fit','all']:fit(args)
    if args.command in ['evaluate','all']:evaluate(args)
    if args.command in ['report','all']:report(args)
