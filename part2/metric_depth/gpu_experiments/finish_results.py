"""Independent selected-run verification and portable GPU-study report."""
from pathlib import Path
import argparse,csv,json,hashlib,sys,tarfile
import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT if (ROOT/'protocol.py').exists() else ROOT.parent
sys.path.insert(0,str(SOURCE));import runtime
import h5py
from scipy.io import loadmat

def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvrows(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def score(p,g):
    mask=np.zeros((480,640),bool);mask[45:471,41:601]=True;mask&=np.isfinite(g)&(g>.001)&(g<10)
    pp=np.clip(p,.001,10).astype(np.float64)[mask];gg=g.astype(np.float64)[mask]
    return {'absrel':float(np.mean(np.abs(pp-gg)/gg)),'rmse_m':float(np.sqrt(np.mean((pp-gg)**2))),'delta1':float(np.mean(np.maximum(pp/gg,gg/pp)<1.25))},mask

def verify(args):
    out=args.output;cfg=js(ROOT/'experiment_config.json');selection=js(out/'selection.json');cal=js(out/'calibration.json')
    assert selection['status']=='frozen' and not selection['test_used_for_selection']
    assert sha(ROOT/'gpu_experiments.py')==selection['source_sha256'] and sha(ROOT/'experiment_config.json')==selection['config_sha256']
    split=js(out/'development_scene_split.json');assert sha(out/'development_scene_split.json')==selection['scene_split_sha256']
    official=loadmat(args.data/'splits.mat');train=(official['trainNdxs'].reshape(-1)).astype(int);test=(official['testNdxs'].reshape(-1)).astype(int)
    assert len(train)==795 and len(test)==654 and not set(train)&set(test)
    assert set(split['fitting_ids'])|set(split['validation_ids'])==set(train)
    assert not set(split['fitting_ids'])&set(split['validation_ids'])
    with h5py.File(args.data/'nyu_depth_v2_labeled.mat','r') as f:
        scenes={int(i):''.join(chr(int(c)) for c in f[f['scenes'][0,i-1]][()].ravel()) for i in train}
    assert not {scenes[i] for i in split['fitting_ids']}&{scenes[i] for i in split['validation_ids']}
    table=csvrows(out/'resolution_comparison.csv');assert set(r['level'] for r in table)==set(cfg['levels'])
    for level in cfg['levels']:
        folder=out/f'dev_{level}';meta=js(folder/'run.json');assert meta['status']=='complete' and meta['split']=='train' and meta['images_evaluated']==795
        assert sha(folder/'run.json')==selection['development_run_sha256'][level]
        records=[js(folder/'samples'/f'{int(i):04d}.json') for i in train]
        assert all(r['matlab_id']==int(i) for r,i in zip(records,train))
        val=[r for r in records if r['matlab_id'] in set(split['validation_ids'])]
        item=next(r for r in table if r['level']==level)
        np.testing.assert_allclose(float(item['validation_absrel']),np.mean([r['absrel'] for r in val]),rtol=1e-10)
    minimum=min(float(r['validation_absrel']) for r in table)
    candidates=[r for r in table if float(r['validation_absrel'])<=minimum+cfg['selection_tolerance']]
    winner=min(candidates,key=lambda r:int(r['encoder_h'])*int(r['encoder_w']))
    assert winner['level']==selection['selected_level']
    assert cal['selection_sha256']==sha(out/'selection.json') and cal['fit_ids']==train.tolist()
    assert cal['training_run_sha256']==sha(out/'selected_train/run.json')
    ratios=[];test_scores=[];corrected_scores=[]
    with h5py.File(args.data/'nyu_depth_v2_labeled.mat','r') as f:
        for label,ids in [('train',train),('test',test)]:
            folder=out/f'selected_{label}';meta=js(folder/'run.json');assert meta['status']=='complete' and meta['split']==label
            for n,image_id in enumerate(ids):
                path=folder/'predictions'/f'{int(image_id):04d}.npy';p=np.load(path,allow_pickle=False);r=js(folder/'samples'/f'{int(image_id):04d}.json')
                assert sha(path)==r['prediction_sha256'] and r['matlab_id']==int(image_id)
                assert p.dtype==np.float32 and p.shape==(480,640) and np.isfinite(p).all() and (p>0).all()
                g=np.asarray(f['depths'][int(image_id)-1]).T.copy();m,mask=score(p,g)
                for k,v in m.items():np.testing.assert_allclose(v,r[k],rtol=1e-8,atol=1e-9)
                np.testing.assert_allclose(np.median(p[mask].astype(float)/g[mask]),r['median_raw_pred_gt_ratio'],rtol=1e-8)
                if label=='train':ratios.append(float(np.median(g[mask].astype(float)/p[mask])))
                else:test_scores.append(m);corrected_scores.append(score(p*np.float32(cal['scale']),g)[0])
                if (n+1)%200==0:print(f'Independent {label} {n+1}/{len(ids)}',flush=True)
    np.testing.assert_allclose(np.median(ratios),cal['scale'],rtol=1e-12)
    final=js(out/'final_summary.json')
    for label,records in [('raw',test_scores),('calibrated',corrected_scores)]:
        item=next(r for r in final['methods'] if r['method']==label)
        for k in ['absrel','rmse_m','delta1']:np.testing.assert_allclose(np.mean([r[k] for r in records]),item[k],rtol=1e-8)
    result={'status':'pass','development_levels_checked':len(table),'selected_train_raw_predictions_checked':795,'selected_test_raw_predictions_checked':654,
        'selected_level':selection['selected_level'],'scale':cal['scale'],'scene_overlap':0,'verifier_sha256':sha(Path(__file__)),
        'scope':'Nonselected-level summaries replayed from stored per-image records; selected-level metrics and calibration fully recomputed from raw predictions.'}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)

def report(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mistune,html,base64
    out=args.output;final=js(out/'final_summary.json');selection=final['selection'];cfg=js(ROOT/'experiment_config.json')
    table=csvrows(out/'resolution_comparison.csv');records=[js(p) for p in sorted((out/'selected_test/samples').glob('*.json'))]
    figures=out/'figures';figures.mkdir(exist_ok=True)
    ratios=np.array([r['median_raw_pred_gt_ratio'] for r in records]);focal=np.array([r['fx_px'] for r in records])/cfg['reference_rgb_fx_px']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained');axes[0].hist(ratios,bins=40);axes[0].axvline(1,color='black');axes[0].set(xlabel='Per-image median raw prediction / GT',ylabel='Test images')
    axes[1].scatter(focal,ratios,s=9,alpha=.6);axes[1].set(xlabel='Estimated RGB fx / reference fx',ylabel='Median prediction / GT',title='Correlation is not causation')
    fig.savefig(figures/'scale_and_focal.png',dpi=130);plt.close(fig)
    md=['# GPU重跑：分辨率、资源与尺度诊断','',f'选定档位：**{selection["selected_level"]}**。选择只使用开发数据场景分离的验证子集，测试未用于挑档位。','',
        '| 档位 | 编码器H×W | 开发AbsRel | 验证AbsRel | 验证δ1 | 推理ms | 峰值分配MiB |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in table:md.append(f'| {r["level"]} | {r["encoder_h"]}×{r["encoder_w"]} | {float(r["all_train_absrel"]):.6f} | {float(r["validation_absrel"]):.6f} | {float(r["validation_delta1"]):.4%} | {float(r["mean_inference_ms"]):.2f} | {r["peak_gpu_allocated_mib"]} |')
    md+=['','## 测试与同设置尺度校准','','| 方法 | AbsRel | RMSE(m) | δ1 |','| --- | ---: | ---: | ---: |']
    for r in final['methods']:md.append(f'| {r["method"]} | {r["absrel"]:.6f} | {r["rmse_m"]:.6f} | {r["delta1"]:.4%} |')
    resource=final['raw_test_resources'];md+=['',f'全局倍率 s={final["calibration"]["scale"]:.8f}，只由新档位的795张开发图确定。不能使用旧CPU倍率或第二轮affine/filter参数直接冒充同设置改进。',
        '',f'逐图尺度中位比的中位数={resource["signed_bias"]["median_of_image_medians"]:.6f}；>1.1有{resource["signed_bias"]["above_1_1"]}张，<0.9有{resource["signed_bias"]["below_0_9"]}张。',
        '',f'边界带AbsRel={resource["all"]["boundary_band_absrel"]:.6f}，非边界区域={resource["all"]["non_boundary_absrel"]:.6f}。固定5% GT跳变、2px扩展，只作filled GT下的诊断。',
        '',f'焦距/尺度相关系数={resource["focal_scale_correlation"]}。参考fx≈518.858px，仅适用于RGB 480×640坐标假设；相关性不能证明主要误差来自焦距。',
        '', '![尺度与焦距](figures/scale_and_focal.png)','',
        '## 测量口径与限制','', '每次模型加载后预热3次。延迟是CUDA同步后的官方infer，包含H2D和官方前后处理，不含输出提取到CPU、文件、指标和绘图。allocated为PyTorch峰值分配，reserved另存，不等于nvidia-smi的进程总显存。CPU测试则显存N/A。与视频模型比较时仍需说明整段摊销和逐图延迟的区别。',
        '', '每图samples JSON保存恢复到480×640 RGB坐标的完整K及fx/fy/cx/cy。confidence只保存分位数，未存整张图；它是单图内部相对误差排名，不是校准概率。',
        '', '非选定档扫描不保存NPY以节省磁盘，核验只能复算其保存的逐图汇总；最终选定档保留全部原始预测并独立核验。',
        '', '本流程只改善实验设计，不预设高分辨率一定更好。若实际结果未改善，也应保留。服务器繁忙会污染计时，运行前应查看GPU占用。',
        '', '代码/权重来源、硬件、精度和源代码hash见各run.json；核验见verification.json。']
    text='\n'.join(md);(out/'REPORT.md').write_text(text,encoding='utf-8')
    class Embedded(mistune.HTMLRenderer):
        def image(self,text,url,title=None):return '<img alt="'+html.escape(text)+'" src="data:image/png;base64,'+base64.b64encode((out/url).read_bytes()).decode()+'">'
    body=mistune.create_markdown(renderer=Embedded(escape=True),plugins=['table'])(text)
    (out/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><style>body{max-width:1100px;margin:30px auto;padding:0 20px;font:16px/1.8 sans-serif}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:7px}</style>'+body,encoding='utf-8')
    print('REPORT.md / REPORT.html generated.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','report','all']);p.add_argument('--data',type=Path,default=SOURCE/'data');p.add_argument('--output',type=Path,default=ROOT/'results/nyu_gpu_resolution_v1');args=p.parse_args()
    if args.command in ['verify','all']:verify(args)
    if args.command in ['report','all']:report(args)
