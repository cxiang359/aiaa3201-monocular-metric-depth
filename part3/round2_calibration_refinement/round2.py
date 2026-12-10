"""Scene-separated development selection of calibration and guided refinement."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parent
FIRST=ROOT.parent/'metric_scale_calibration'
sys.path.insert(0,str(FIRST))
import calibrate as first
from calibrate import PART2,NYULabeled,load_splits,course_mask,evaluate_depth,read_json,write_json,write_csv,digest,load_prediction,background_blur
import cv2

TRAIN=FIRST/'cache/nyu_train_vits'
BASELINE=PART2/'results/nyu_test_vits'
DATA=PART2/'data'


def scene_partition(scene_by_id,seed,fraction):
    names=sorted(set(scene_by_id.values()),key=lambda s:hashlib.sha256((seed+'|'+s).encode()).hexdigest())
    count=max(1,int(round(len(names)*fraction)))
    if count>=len(names):raise ValueError('Need multiple fitting and validation scenes')
    validation_scenes=set(names[:count])
    fitting=sorted(i for i,s in scene_by_id.items() if s not in validation_scenes)
    validation=sorted(i for i,s in scene_by_id.items() if s in validation_scenes)
    if not fitting or not validation:raise ValueError('Empty fitting or validation set')
    return fitting,validation,sorted(validation_scenes)


def weighted_median(values,weights):
    values=np.asarray(values,np.float64);weights=np.asarray(weights,np.float64)
    if values.size==0 or values.shape!=weights.shape or not np.isfinite(values).all() or not np.isfinite(weights).all() or not (weights>0).all():raise ValueError('Invalid weighted median input')
    order=np.argsort(values,kind='stable');v=values[order];w=weights[order]
    return float(v[np.searchsorted(np.cumsum(w),w.sum()/2,side='left')])


def guided_refinement(depth,rgb,settings):
    if settings['name']=='none':return depth.copy()
    guide=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    kernel=(2*settings['radius']+1,)*2
    box=lambda a:cv2.boxFilter(a,cv2.CV_32F,kernel,normalize=True,borderType=cv2.BORDER_REFLECT_101)
    mi=box(guide);mp=box(depth)
    var=np.maximum(box(guide*guide)-mi*mi,0)
    covariance=box(guide*depth)-mi*mp
    a=covariance/(var+settings['epsilon']);b=mp-a*mi
    result=box(a)*guide+box(b)
    blend=settings['blend']
    return np.maximum((1-blend)*depth+blend*result,np.float32(.000001)).astype(np.float32)


def transform(pred,rgb,parameters,filter_settings):
    result=np.maximum(pred*np.float32(parameters['a'])+np.float32(parameters['b']),np.float32(.000001))
    return guided_refinement(result.astype(np.float32),rgb,filter_settings)


def edge_scores(pred,gt,threshold=.2,tolerance=2):
    mask=course_mask(gt)
    interior=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    def edges(d):
        d=np.clip(d,.001,10)
        ex=np.zeros(d.shape,bool);ey=np.zeros(d.shape,bool)
        ex[:,:-1]=np.abs(d[:,1:]-d[:,:-1])>threshold
        ey[:-1,:]=np.abs(d[1:,:]-d[:-1,:])>threshold
        return (ex|ey)&interior
    pe=edges(pred);ge=edges(gt);kernel=np.ones((2*tolerance+1,)*2,np.uint8)
    gd=cv2.dilate(ge.astype(np.uint8),kernel).astype(bool);pd=cv2.dilate(pe.astype(np.uint8),kernel).astype(bool)
    precision=float((pe&gd).sum()/pe.sum()) if pe.any() else float(not ge.any())
    recall=float((ge&pd).sum()/ge.sum()) if ge.any() else float(not pe.any())
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {'edge_precision':precision,'edge_recall':recall,'edge_f1':f1}


def summarize(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in ['absrel','rmse_m','delta1','edge_precision','edge_recall','edge_f1','postprocess_ms']}


def fit_parameters(ids,config):
    ps=[];gs=[];ws=[];scales=[]
    stride=config['sampling_stride']
    sample_mask=np.zeros((480,640),bool);sample_mask[45:471:stride,41:601:stride]=True
    with NYULabeled(DATA/'nyu_depth_v2_labeled.mat') as dataset:
        for n,image_id in enumerate(ids):
            pred,_=load_prediction(TRAIN,image_id-1);_,gt=dataset.read(image_id-1)
            mask=course_mask(gt);scales.append(float(np.median(gt[mask].astype(np.float64)/pred[mask])))
            use=mask&sample_mask;p=pred[use].astype(np.float64);g=gt[use].astype(np.float64)
            if not len(p):raise ValueError('No sampled fitting pixels')
            ps.append(p);gs.append(g);ws.append(np.full(p.shape,1/(len(ids)*len(p)),np.float64))
            if (n+1)%200==0:print(f'Fitting inputs {n+1}/{len(ids)}',flush=True)
    p=np.concatenate(ps);g=np.concatenate(gs);w=np.concatenate(ws)
    scale=weighted_median(g/p,w*p/g)
    from scipy.optimize import minimize
    def loss(ab):return float(np.sum(w*np.abs(np.clip(ab[0]*p+ab[1],.001,10)-g)/g))
    result=minimize(loss,[scale,0.],method='Powell',bounds=config['affine_bounds'],options={'maxiter':30,'xtol':1e-5,'ftol':1e-7})
    if not result.success:raise RuntimeError('Predeclared affine fit did not converge: '+str(result.message))
    return {'identity':{'a':1.,'b':0.},'median':{'a':float(np.median(scales)),'b':0.},
            'absrel_scale':{'a':scale,'b':0.},'affine':{'a':float(result.x[0]),'b':float(result.x[1])},
            '_fit':{'matlab_ids':ids,'sampled_pixels':len(p),'stride':stride,'affine_success':bool(result.success),'affine_objective':float(result.fun),'affine_iterations':int(result.nit)}}


def prepare(out):
    cfg=read_json(ROOT/'config.json');out.mkdir(parents=True,exist_ok=True)
    if (out/'scene_split.json').exists():
        stored=read_json(out/'scene_split.json')
        if stored['config_sha256']!=digest(ROOT/'config.json'):raise ValueError('Split configuration changed')
        return stored
    ids=load_splits(DATA/'splits.mat')['train'];scenes={}
    with NYULabeled(DATA/'nyu_depth_v2_labeled.mat') as dataset:
        for index in ids:
            text=''.join(chr(int(c)) for c in dataset.file[dataset.file['scenes'][0,index]][()].ravel())
            scenes[int(index)+1]=text
    fit_ids,val_ids,val_scenes=scene_partition(scenes,cfg['scene_seed'],cfg['validation_scene_fraction'])
    split={'fit_ids':fit_ids,'validation_ids':val_ids,'validation_scenes':val_scenes,'scene_by_id':scenes,
           'fit_scene_count':len({scenes[i] for i in fit_ids}),'validation_scene_count':len(val_scenes),
           'config_sha256':digest(ROOT/'config.json'),'official_split_sha256':digest(DATA/'splits.mat')}
    write_json(out/'scene_split.json',split)
    write_json(out/'preregistration.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'config_sha256':digest(ROOT/'config.json'),'source_sha256':digest(Path(__file__)),'plan_sha256':digest(ROOT/'PLAN.md'),'candidate_count':12,'test_used_for_selection':False})
    print(f'Scene split: fitting {len(fit_ids)} images/{split["fit_scene_count"]} scenes; validation {len(val_ids)} images/{len(val_scenes)} scenes',flush=True)
    return split


def select(out):
    cfg=read_json(ROOT/'config.json');split=prepare(out)
    if (out/'frozen_method.json').exists():
        frozen=read_json(out/'frozen_method.json')
        if frozen['source_sha256']!=digest(Path(__file__)) or frozen['config_sha256']!=digest(ROOT/'config.json'):raise ValueError('Frozen source/config changed; use a new output')
        print('Method already frozen; not reselecting.',flush=True);return
    parameters=fit_parameters(split['fit_ids'],cfg);write_json(out/'fitting_parameters.json',parameters)
    recipes=[{'name':m+'__'+f['name'],'calibration':m,'filter':f,'parameters':parameters[m]} for m in cfg['calibration_methods'] for f in cfg['filters']]
    rows=[];metrics={r['name']:[] for r in recipes}
    with NYULabeled(DATA/'nyu_depth_v2_labeled.mat') as dataset:
        for n,image_id in enumerate(split['validation_ids']):
            pred,_=load_prediction(TRAIN,image_id-1);rgb,gt=dataset.read(image_id-1)
            for recipe in recipes:
                start=time.perf_counter();depth=transform(pred,rgb,recipe['parameters'],recipe['filter']);ms=(time.perf_counter()-start)*1000
                values={**evaluate_depth(depth,gt),**edge_scores(depth,gt,cfg['edge_threshold_m'],cfg['edge_tolerance_px']),'postprocess_ms':ms}
                record={'method':recipe['name'],'matlab_id':image_id,**values};rows.append(record);metrics[recipe['name']].append(record)
            if (n+1)%25==0:print(f'Validation {n+1}/{len(split["validation_ids"])} x {len(recipes)} candidates',flush=True)
    table=[{'method':r['name'],'calibration':r['calibration'],'filter':r['filter']['name'],**summarize(metrics[r['name']])} for r in recipes]
    write_csv(out/'validation_per_image.csv',rows);write_csv(out/'validation_candidates.csv',table)
    minimum=min(r['absrel'] for r in table)
    eligible=[r for r in table if r['absrel']<=minimum+cfg['selection_tolerance']]
    complexity={'identity':0,'median':1,'absrel_scale':1,'affine':2}
    winner=min(eligible,key=lambda r:(r['filter']!='none',complexity[r['calibration']],next(i for i,x in enumerate(table) if x['method']==r['method'])))
    selected=next(r for r in recipes if r['name']==winner['method'])
    print('Validation-only winner: '+winner['method']+f'; AbsRel={winner["absrel"]:.6f}',flush=True)
    # Same fixed estimation algorithm, refitted once on all official development IDs.
    all_ids=sorted(split['fit_ids']+split['validation_ids']);final_parameters=fit_parameters(all_ids,cfg)
    frozen={'status':'frozen','created_utc':datetime.now(timezone.utc).isoformat(),'selected_name':selected['name'],
            'calibration':selected['calibration'],'filter':selected['filter'],'parameters':final_parameters[selected['calibration']],
            'validation_parameters':selected['parameters'],'validation_metrics':winner,
            'refit_matlab_ids':all_ids,'selection_split':'scene-disjoint subset of official trainNdxs',
            'test_used_for_selection':False,'source_sha256':digest(Path(__file__)),'config_sha256':digest(ROOT/'config.json'),
            'scene_split_sha256':digest(out/'scene_split.json'),'validation_table_sha256':digest(out/'validation_candidates.csv'),
            'training_run_sha256':digest(TRAIN/'run.json'),'first_round_calibration_sha256':digest(FIRST/'results/nyu_global_scale_v1/calibration.json')}
    write_json(out/'refit_parameters.json',final_parameters);write_json(out/'frozen_method.json',frozen)


def test_recipes(frozen,cfg):
    s=read_json(FIRST/'results/nyu_global_scale_v1/calibration.json')['scale']
    none=cfg['filters'][0]
    return [{'name':'raw','parameters':{'a':1.,'b':0.},'filter':none},
            {'name':'round1','parameters':{'a':s,'b':0.},'filter':none},
            {'name':'round2_calibration_only','parameters':frozen['parameters'],'filter':none},
            {'name':'round2_filter_only','parameters':{'a':1.,'b':0.},'filter':frozen['filter']},
            {'name':'round2_combined','parameters':frozen['parameters'],'filter':frozen['filter']}]


def evaluate(out):
    cfg=read_json(ROOT/'config.json');frozen=read_json(out/'frozen_method.json')
    if frozen['source_sha256']!=digest(Path(__file__)) or frozen['config_sha256']!=digest(ROOT/'config.json'):raise ValueError('Frozen method changed')
    ids=load_splits(DATA/'splits.mat')['test'];recipes=test_recipes(frozen,cfg)
    if set(frozen['refit_matlab_ids'])&set((ids+1).tolist()):raise ValueError('Test overlap')
    first.validate_run(BASELINE,'test',ids)
    rows=[];metrics={r['name']:[] for r in recipes}
    with NYULabeled(DATA/'nyu_depth_v2_labeled.mat') as dataset:
        for n,index in enumerate(ids):
            pred,record=load_prediction(BASELINE,int(index));rgb,gt=dataset.read(index)
            for recipe in recipes:
                start=time.perf_counter();depth=transform(pred,rgb,recipe['parameters'],recipe['filter']);ms=(time.perf_counter()-start)*1000
                values={**evaluate_depth(depth,gt),**edge_scores(depth,gt,cfg['edge_threshold_m'],cfg['edge_tolerance_px']),'postprocess_ms':ms}
                if recipe['name']=='raw':
                    for k in ['absrel','rmse_m','delta1']:np.testing.assert_allclose(values[k],record[k],rtol=1e-8,atol=1e-9)
                row={'method':recipe['name'],'matlab_id':int(index)+1,'prediction_sha256':record['prediction_sha256'],**values}
                rows.append(row);metrics[recipe['name']].append(row)
            if (n+1)%100==0:print(f'Final test {n+1}/{len(ids)} x {len(recipes)} ablations',flush=True)
    table=[{'method':r['name'],**summarize(metrics[r['name']])} for r in recipes]
    write_csv(out/'test_comparison.csv',table);write_csv(out/'test_per_image.csv',rows)
    before=np.array([r['absrel'] for r in metrics['raw']]);old=np.array([r['absrel'] for r in metrics['round1']]);new=np.array([r['absrel'] for r in metrics['round2_combined']])
    summary={'status':'complete','selected_name':frozen['selected_name'],'parameters':frozen['parameters'],'filter':frozen['filter'],
        'test_images':len(ids),'fitting_images':len(read_json(out/'scene_split.json')['fit_ids']),'validation_images':len(read_json(out/'scene_split.json')['validation_ids']),
        'methods':{r['method']:{k:v for k,v in r.items() if k!='method'} for r in table},
        'relative_absrel_reduction_vs_raw_percent':float(100*(before.mean()-new.mean())/before.mean()),
        'relative_absrel_reduction_vs_round1_percent':float(100*(old.mean()-new.mean())/old.mean()),
        'improved_vs_raw':int((new<before-1e-12).sum()),'worsened_vs_raw':int((new>before+1e-12).sum()),
        'improved_vs_round1':int((new<old-1e-12).sum()),'worsened_vs_round1':int((new>old+1e-12).sum()),
        'frozen_method_sha256':digest(out/'frozen_method.json'),'source_sha256':digest(Path(__file__)),
        'timing_note':'Single CPU transform call per image; includes copies/calibration/refinement, excludes model, I/O and metrics; descriptive, not used for candidate selection.'}
    write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import mistune,base64,html
    cfg=read_json(ROOT/'config.json');s=read_json(out/'summary.json');frozen=read_json(out/'frozen_method.json')
    recipes={r['name']:r for r in test_recipes(frozen,cfg)}
    with (out/'test_per_image.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    lookup={(r['method'],int(r['matlab_id'])):r for r in rows}
    figdir=out/'figures';demo=out/'demo';figdir.mkdir(exist_ok=True);demo.mkdir(exist_ok=True)
    details=[]
    with NYULabeled(DATA/'nyu_depth_v2_labeled.mat') as dataset:
        for image_id in cfg['fixed_case_ids']:
            pred,_=load_prediction(BASELINE,image_id-1);rgb,gt=dataset.read(image_id-1)
            old=transform(pred,rgb,recipes['round1']['parameters'],recipes['round1']['filter'])
            new=transform(pred,rgb,frozen['parameters'],frozen['filter']);mask=course_mask(gt)
            errors=[]
            for depth in [old,new]:
                error=np.full(gt.shape,np.nan);error[mask]=np.abs(np.clip(depth,.001,10)[mask]-gt[mask]);errors.append(error)
            fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
            fig.suptitle(f'NYU {image_id} | Round 1 AbsRel {float(lookup[("round1",image_id)]["absrel"]):.4f} -> Round 2 {float(lookup[("round2_combined",image_id)]["absrel"]):.4f}')
            panels=[(rgb,'RGB',None),(gt,'Filled GT (0-10m)','depth'),(old,'Round 1 (0-10m)','depth'),(new,'Round 2 (0-10m)','depth'),(errors[0],'Round 1 error (0-2m)','error'),(errors[1],'Round 2 error (0-2m)','error')]
            for ax,(array,title,kind) in zip(axes.flat,panels):
                if kind:
                    im=ax.imshow(np.ma.masked_invalid(array),cmap='viridis' if kind=='depth' else 'inferno',vmin=0,vmax=10 if kind=='depth' else 2);fig.colorbar(im,ax=ax,fraction=.04)
                else:ax.imshow(array)
                ax.set_title(title);ax.axis('off')
            fig.savefig(figdir/f'nyu_{image_id:04d}.png',dpi=110);plt.close(fig)
            images=[]
            for label,depth in [('round1',old),('round2',new)]:
                app,alpha=background_blur(rgb,depth,cfg['demo']);Image.fromarray(app).save(demo/f'nyu_{image_id:04d}_{label}.png');images.append(app)
            Image.fromarray(np.concatenate([rgb,*images],axis=1)).save(demo/f'nyu_{image_id:04d}_comparison.png')
            details.append({'matlab_id':image_id,**{m:float(lookup[(m,image_id)]['absrel']) for m in recipes}})
    write_json(out/'case_details.json',details)
    with (out/'validation_candidates.csv').open(encoding='utf-8-sig') as f:validation=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained');ax.barh([r['method'] for r in validation],[float(r['absrel']) for r in validation]);ax.set(xlabel='Scene-held-out validation AbsRel (lower)',title='12 predeclared development candidates; no test selection');fig.savefig(figdir/'validation_candidates.png',dpi=120);plt.close(fig)
    ids=sorted(i for method,i in lookup if method=='raw');old=np.array([float(lookup[('round1',i)]['absrel']) for i in ids]);new=np.array([float(lookup[('round2_combined',i)]['absrel']) for i in ids])
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.hist(new-old,bins=40);ax.axvline(0,color='black');ax.set(xlabel='Round 2 - round 1 AbsRel (negative = improved)',ylabel='Test images');fig.savefig(figdir/'test_changes.png',dpi=130);plt.close(fig)
    split=read_json(out/'scene_split.json')
    md=['# Part 3 第二轮：场景分离验证与方法选择','',f'拟合：{s["fitting_images"]} 张/{split["fit_scene_count"]} 场景；验证：{s["validation_images"]} 张/{split["validation_scene_count"]} 场景。两侧场景无重叠。','',
        '## 预先固定的方法与选择','', '比较 identity、中位倍率、采样 AbsRel 倍率、affine 四种校准，各配无滤波及两种固定 RGB 引导细化，共12个候选。方法和参数由官方开发数据的场景分离验证选择，测试数据只在冻结方法后用于最终对照。',
        '',f'验证选中 **{s["selected_name"]}**；全795张开发图按同一规则重拟合参数：a={s["parameters"]["a"]:.8f}，b={s["parameters"]["b"]:.8f}m。滤波设置：{s["filter"]}。','',
        '![验证候选](figures/validation_candidates.png)','',
        '| 方法 | AbsRel ↓ | RMSE(m) ↓ | δ1 ↑ | 边缘F1 ↑ | 处理ms |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,m in s['methods'].items():md.append(f'| {name} | {m["absrel"]:.6f} | {m["rmse_m"]:.6f} | {m["delta1"]:.4%} | {m["edge_f1"]:.4f} | {m["postprocess_ms"]:.3f} |')
    md += ['',f'相对原始模型 AbsRel 降低 {s["relative_absrel_reduction_vs_raw_percent"]:.3f}%；相对第一轮降低 {s["relative_absrel_reduction_vs_round1_percent"]:.3f}%（负数为退化）。与第一轮逐图比较：{s["improved_vs_round1"]} 张改善、{s["worsened_vs_round1"]} 张退化。',
        '', '第二轮不保证超过第一轮。如果滤波选为 none，表示预设引导细化在开发验证的主指标上未被选中，不能为了视觉效果额外换一个测试表现更好的候选。滤波可能过度平滑或复制颜色纹理；单一倍率/仿射变换仍不能恢复缺失结构。',
        '', '![相对第一轮的变化](figures/test_changes.png)','',
        '## 固定案例与应用','', '这些测试案例在第二轮前已被查看，因此实验为探索性评估，不宣称全流程盲测。未据此再选参数。深度固定0–10m、误差固定0–2m，外围未评价区域不可当作零误差。']
    for d in details:
        i=d['matlab_id'];md += ['',f'### NYU {i}','',f'AbsRel 原始={d["raw"]:.6f}，第一轮={d["round1"]:.6f}，第二轮={d["round2_combined"]:.6f}。','',f'![深度对比](figures/nyu_{i:04d}.png)','',f'![RGB / 第一轮虚化 / 第二轮虚化](demo/nyu_{i:04d}_comparison.png)']
    md += ['', '## 解释和限制','', '边缘指标使用固定0.2m相邻跳变、2px容忍和课程有效区域内部，是补充诊断，不是官方排名；它会受到深度尺度及filled GT影响。不能仅凭边缘F1判断几何质量。',
        '', '拟合的倍率和affine目标使用固定间隔采样，以降低成本；验证/测试使用全部有效像素。AbsRel倍率的加权中位数最小化未裁剪采样目标，affine优化带clip的采样目标，两者都不宣称达到完整测试损失的最优。',
        '', '处理时间是每图单次CPU校准/复制/滤波调用，排除模型、读写、指标与绘图；仅作描述，没有用它挑测试优胜者。第一轮表使用相同第二轮计时口径重新执行，不与第一轮仅乘法计时混为一谈。',
        '', '原模型、第一轮倍率与旧结果保持不变。固定米制虚化共用2m阈值、1m过渡和sigma=12px，不逐图归一化。应用效果变化不能证明深度更准，也可能出现渗色。',
        '', '代码与方法参考：Kaiming He et al., Guided Image Filtering, ECCV 2010，https://people.csail.mit.edu/kaiming/eccv10/index.html 。本文自行实现局部线性灰度引导模型，未声称新的滤波算法。',
        '', '独立核验记录：verification.json。运行说明：[README](../../README.md)。']
    text='\n'.join(md);(out/'REPORT.md').write_text(text,encoding='utf-8')
    class Embedded(mistune.HTMLRenderer):
        def image(self,text,url,title=None):return '<img alt="'+html.escape(text)+'" src="data:image/png;base64,'+base64.b64encode((out/url).read_bytes()).decode()+'">'
    body=mistune.create_markdown(renderer=Embedded(escape=True),plugins=['table'])(text)
    (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>Part 3 Round 2</title><style>body{max-width:1200px;margin:30px auto;padding:0 20px;font:16px/1.8 Segoe UI,Microsoft YaHei,sans-serif}img{width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd8e1;padding:7px}</style>'+body,encoding='utf-8')
    print('Round 2 report and application comparisons generated.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','select','evaluate','report','all']);p.add_argument('--output',type=Path,default=ROOT/'results/round2_v1');args=p.parse_args()
    if args.command=='prepare':prepare(args.output)
    if args.command in ['select','all']:select(args.output)
    if args.command in ['evaluate','all']:evaluate(args.output)
    if args.command in ['report','all']:report(args.output)
