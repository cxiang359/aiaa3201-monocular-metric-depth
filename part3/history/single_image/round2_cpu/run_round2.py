"""Cache-based, CPU-only prediction and scoring. Use --help."""
import argparse, csv, hashlib, json, resource, sys, time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from repair import Profile,predictions,valid

PROFILES={
    'default':Profile(),
    'conservative':Profile(.22,.90,.70,.60),
    'permissive':Profile(.42,.58,.55,.85),
}
MODELS=('hplus','moge','student')
BASELINES=('E0_H+','E0_MoGe','E0_Student_PointMap','E5_simple_mean','E5_fixed_weight','E5_adaptive')
TUNABLE={'E7_strict','E7_aligned','E8_finite','E9_local','E10_full','X_aligned_local'}
CATS=('posinf','other_invalid','finite_above_max','finite_within_max')
METRICS=('absrel','delta1','rmse')
HOLDOUT={'alley','cave','temple'}
OLD_EPS=1e-10

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows: raise ValueError(f'No data: {p}')
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,a):p.write_text(json.dumps(a,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha(data):return hashlib.sha256(data).hexdigest()
def fingerprint(a):return sha(np.asarray(a,dtype='<f8',order='C').tobytes())
def table(p):
    rows=read(p)
    if len(rows)!=124 or len({r['opaque'] for r in rows})!=124 or len({r['image_id'] for r in rows})!=124:
        raise ValueError('Expected 124 unique images in the frozen development manifest')
    if len({r['family'] for r in rows})!=7 or {r['group'] for r in rows}!={'dev'} or any(r['family'] in HOLDOUT for r in rows):
        raise ValueError('Unexpected families or attempted holdout use')
    for r in rows:
        x=Path(r['opaque'])
        if x.name!=str(x) or x.suffix!='.png' or not x.stem.isdecimal():raise ValueError('Unsafe opaque name')
    return rows

def locked_config(configs_root,model):
    p=configs_root/model/'run.json'
    if p.exists():
        x=json.loads(p.read_text())['config']
        return sha(json.dumps(x,sort_keys=True).encode()),x
    raise FileNotFoundError(p)

def pixels(opaque,root,rgb,expected,check_rgb=True):
    """This function receives only an opaque basename, no label keys."""
    path=Path(opaque)
    if path.name!=str(path) or not path.stem.isdecimal() or path.suffix!='.png':
        raise ValueError('Invalid RGB identifier')
    with Image.open(rgb/path) as im: shape=im.size[::-1]
    rgb_hash=sha((rgb/path).read_bytes()) if check_rgb else None
    result=[]
    for model in MODELS:
        f=root/model/(path.stem+'.npz')
        with np.load(f,allow_pickle=False) as a:
            d,mask=a['depth'].astype('float64'),a['mask'].astype(bool)
            focal=float(a['focal_px']);rhash=str(a['rgb_sha256']);config=str(a['config_sha256'])
        good=d.shape==mask.shape==shape and np.isfinite(focal) and focal>0 and config==expected[model][0] and (not check_rgb or rhash==rgb_hash)
        if not good:
            raise ValueError(f'{model}/{f.name}: shape, focal, RGB or configuration mismatch')
        raw_invalid=count_bad(d)
        result.append((d,mask,focal,dict(opaque=opaque,model=model,width=shape[1],height=shape[0],
                           raw_invalid=raw_invalid,model_mask_invalid=int((~mask).sum()),focal_px=focal,
                           rgb_sha256=rhash,config_sha256=config,status='pass')))
    return result

def count_bad(d):return int((~valid(d)).sum())
def same(a,b):return (a==b)|(np.isnan(a)&np.isnan(b))

def make(datasets,fusion):
    (h,hv,hf,_),(m,mv,_,_),(s,sv,sf,_)=datasets
    f=fusion.focal_candidate(hf,sf); d=fusion.depth_candidate(h,m,mv)
    scales,why=fusion.methods(f,d)
    man={k:h*scales[k] for k in ('E5_simple_mean','E5_fixed_weight','E5_adaptive')}
    out=[('fixed',k,x,x,why if k=='E5_adaptive' else '') for k,x in zip(BASELINES[:3],(h,m,s))]
    out[2]=('fixed',BASELINES[2],s,s,'')
    out.extend(('fixed',k,x,h,why if k=='E5_adaptive' else '') for k,x in man.items())
    for name,p in PROFILES.items():
        for key,y,b,note in predictions(h,m,s,hv,mv,sv,man['E5_adaptive'],p):
            if name=='default' or key in TUNABLE:
                out.append((name,key,y,b,note))
    return out

def qual_scores(pred,gt,mask,cap):
    d=pred[mask]; z=gt[mask].astype('float64')
    score=np.clip(np.nan_to_num(d,nan=.001,posinf=cap,neginf=.001),.001,cap)
    err=np.abs(score-z)/z
    return dict(absrel=float(np.mean(err)),delta1=float(np.mean(np.maximum(score/z,z/score)<1.25)),
                rmse=float(np.sqrt(np.mean((score-z)**2))),bad_pixels=count_bad(d)),err

def audit_error(d,z,gt_mask,err,cap=1000.):
    ok=valid(d)
    codes=(np.isposinf(d),~ok&~np.isposinf(d),ok&(d>cap),ok&(d<=cap))
    for key,mask in zip(CATS,codes):
        yield dict(category=key,pixels=int(mask.sum()),view_pixels=mask.size,valid_gt_pixels=int(mask[gt_mask].sum()),
                   total_gt_pixels=len(err),absrel_error_sum=float(err[mask[gt_mask]].sum()),frame_error_sum=float(err.sum()))

def agg(rs,key,by):
    gs=defaultdict(list)
    for r in rs:gs[r[by]].append(float(r[key]))
    return float(np.mean([np.mean(v) for v in gs.values()]))

def choose(rows,images):
    fam=sorted({r['family'] for r in images})
    select=[]; folds=[]; merged=[]
    choices=defaultdict(list)
    for r in rows: choices[(r['method'],r['profile'])].append(r)
    bymethod=defaultdict(list)
    for m,p in choices:bymethod[m].append(p)
    for held in fam:
        train=[r['image_id'] for r in images if r['family']!=held]
        val=[r['image_id'] for r in images if r['family']==held]
        assert set(train).isdisjoint(val) and len(train)+len(val)==124
        picked={}
        for m,profiles in bymethod.items():
            rank=[]
            for p in profiles:
                train_rows=[r for r in choices[m,p] if r['family']!=held]
                triple=(agg(train_rows,'absrel','sequence'),-agg(train_rows,'delta1','sequence'),agg(train_rows,'rmse','sequence'))
                rank.append((triple,p))
            _,winner=min(rank)
            picked[m]=winner
            for (error,negative_delta,rmse),p in sorted(rank):
                select.append(dict(validation_family=held,method=m,profile=p,train_absrel=error,
                    train_delta1=-negative_delta,train_rmse=rmse,chosen=p==winner))
            merged += [r for r in choices[m,winner] if r['family']==held]
        folds.append(dict(validation_family=held,train_families=[f for f in fam if f!=held],train_images=train,validation_images=val,chosen=picked))
    for m in bymethod:
        hit=[r['image_id'] for r in merged if r['method']==m]
        if len(hit)!=124 or len(set(hit))!=124:raise AssertionError(m)
    return merged,folds,select

def summarize(rows):
    methods=sorted({r['method'] for r in rows})
    tab=[];fam=[]
    for m in methods:
        rr=[r for r in rows if r['method']==m]
        for label,col in [('sequence','sequence'),('image','image_id'),('family','family')]:
            for omitted in ('','bandage','ambush'):
                use=[r for r in rr if r['family']!=omitted]
                tab.append(dict(method=m,aggregation=label,omitted=omitted,images=len(use),
                       **{k:agg(use,k,col) for k in METRICS},mean_changed=agg(use,'changed_fraction',col)))
        for f in sorted({r['family'] for r in rr}):
            use=[r for r in rr if r['family']==f]
            fam.append(dict(method=m,family=f,images=len(use),**{k:agg(use,k,'image_id') for k in METRICS},
                            mean_changed=agg(use,'changed_fraction','image_id'),
                            mean_invalid=agg(use,'raw_invalid_fraction','image_id'),
                            e6_switches=sum(r['note']=='student_fewer_invalid' for r in use)))
    return tab,fam

def bootstrap(rows,methods,fixed='E0_Student_PointMap'):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:grouped[r['method']][r['family'],r['sequence']].append(r['absrel'])
    base={k:np.mean(v) for k,v in grouped[fixed].items()}
    families=sorted({k[0] for k in base});rng=np.random.default_rng(1207)
    sample=rng.integers(0,len(families),size=(4000,len(families)))
    out=[]
    for m in methods:
        d={k:float(base[k]-np.mean(v)) for k,v in grouped[m].items()}
        seqs=[np.array([v for (f,_),v in d.items() if f==fa]) for fa in families]
        sums=np.array([v.sum() for v in seqs]);cnt=np.array([len(v) for v in seqs])
        b=sums[sample].sum(axis=1)/cnt[sample].sum(axis=1)
        out.append(dict(method=m,reference=fixed,mean_gain=float(np.mean(list(d.values()))),
                        low=float(np.quantile(b,.025)),high=float(np.quantile(b,.975)),
                        family_sequence_wins=sum(np.mean(v)>1e-9 for v in seqs),seed=1207,replicates=4000))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit','predict-hashes','score'])
    for name in ('map','cache','rgb','out','repro'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--locked-configs',type=Path);p.add_argument('--depth',type=Path);p.add_argument('--verify-predictions',type=Path);p.add_argument('--previous-per-image',type=Path)
    p.add_argument('--require-no-gpu',action='store_true')
    a=p.parse_args()
    if a.require_no_gpu and (Path('/dev/nvidia0').exists() or Path('/sys/class/drm/card0/device/vendor').exists() and
            Path('/sys/class/drm/card0/device/vendor').read_text().strip()=='0x10de'):
        p.error('A GPU was detected; launch a no-GPU instance instead.')
    sys.path.insert(0,str(a.repro.resolve()))
    import fusion
    from pilot_cpu import load_truth
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=table(a.map)
    if a.stage in ('audit','predict-hashes') and (a.depth or a.previous_per_image):p.error('Prediction-only stages cannot receive scoring paths')
    if a.stage=='score' and not (a.depth and a.verify_predictions and a.previous_per_image):p.error('Score requires prior predicted hashes, depth and old CSV for baseline reconciliation')
    compare={}
    if a.verify_predictions:
        compare={(r['opaque'],r['profile'],r['method']):r['prediction_sha256'] for r in read(a.verify_predictions)}
    previous=defaultdict(dict)
    if a.previous_per_image:
        for r in read(a.previous_per_image):
            if r['method'] in BASELINES:previous[(r['image_id'],r['method'])]=r
    audit=[];breakdown=[];previous_check=[];res=[];hashes=[];sensitivity=[];start=time.monotonic()
    expected={m:locked_config(a.cache,m) for m in MODELS}
    if a.locked_configs and {m:v[1] for m,v in expected.items()}!=json.loads(a.locked_configs.read_text()):
        raise ValueError('Cache configuration does not match the committed round-one snapshot')
    zf=None
    try:
        for meta in manifest:
            opaque=meta['opaque']
            arrays=pixels(opaque,a.cache,a.rgb,expected)
            audit.extend(r for _,_,_,r in arrays)
            if a.stage=='audit':continue
            candidates=make(arrays,fusion)
            hr=[dict(opaque=opaque,profile=p,method=m,prediction_sha256=fingerprint(d)) for p,m,d,_,_ in candidates]
            hashes+=hr
            if a.stage=='predict-hashes':continue
            for r in hr:
                key=(opaque,r['profile'],r['method'])
                if r['prediction_sha256']!=compare.get(key):raise AssertionError(f'Prediction changed before scoring: {key}')
            if zf is None:zf=ZipFile(a.depth)
            truth,_,valid_gt=load_truth(zf,meta)
            if truth.shape!=arrays[0][0].shape:raise ValueError(f'Truth shape mismatch: {opaque}')
            here={k:meta[k] for k in ('image_id','family','sequence','group')}
            for profile,method,d,b,note in candidates:
                met,err=qual_scores(d,truth,valid_gt,1000.)
                key=(meta['image_id'],method)
                if method in BASELINES:
                    old=previous[key]
                    biggest=max(abs(met[k]-float(old[k])) for k in METRICS)
                    bad_match=met['bad_pixels']==int(old['bad_pixels'])
                    previous_check.append(dict(image_id=meta['image_id'],method=method,max_abs_diff=biggest,bad_match=bad_match))
                    if biggest>OLD_EPS or not bad_match: raise AssertionError(f'Baseline mismatch {key}: {biggest}, bad match {bad_match}')
                changed=~same(d,b); local=changed[valid_gt]; _,baseerr=qual_scores(b,truth,valid_gt,1000.)
                diff=baseerr-err
                res.append(dict(**here,method=method,profile=profile,**met,changed_fraction=float(changed.mean()),
                                raw_invalid_fraction=count_bad(d)/d.size,note=note,changed_gt_pixels=int(local.sum()),
                                changed_error_gain=float(diff[local].sum()/len(err)),unchanged_error_gain=float(diff[~local].sum()/len(err)),
                                repaired_error_mass=float(np.maximum(diff[local],0).sum()/len(err)),
                                newly_added_error_mass=float(np.maximum(-diff[local],0).sum()/len(err))))
                if method in BASELINES and profile=='fixed':
                    breakdown.extend(dict(**here,method=method,**v) for v in audit_error(d,truth,valid_gt,err))
                for cap in (100.,200.,500.):
                    mask=valid_gt&(truth<=cap)
                    if mask.any():sensitivity.append(dict(**here,method=method,profile=profile,cap_m=cap,**qual_scores(d,truth,mask,cap)[0]))
    finally:
        if zf:zf.close()
    write(a.out/'cache_audit.csv',audit)
    if hashes:write(a.out/'prediction_hashes.csv',hashes)
    if a.stage=='score':
        if len(compare)!=len(hashes):raise AssertionError('Hash table coverage mismatch')
        merged,folds,search=choose(res,manifest)
        summary,families=summarize(merged)
        write(a.out/'per_image.csv',merged);write(a.out/'summary.csv',summary);write(a.out/'per_family.csv',families)
        write(a.out/'error_breakdown.csv',breakdown)
        selected={(r['image_id'],r['method'],r['profile']) for r in merged}
        caps=[r for r in sensitivity if (r['image_id'],r['method'],r['profile']) in selected]
        totals=[dict(method=m,cap_m=cap,n=len(rs),**{k:agg(rs,k,'sequence') for k in METRICS})
                for m in sorted({r['method'] for r in caps}) for cap in (100.,200.,500.)
                if (rs:=[r for r in caps if r['method']==m and r['cap_m']==cap])]
        write(a.out/'cap_sensitivity.csv',totals)
        write(a.out/'baseline_checks.csv',previous_check);write(a.out/'training_search.csv',search)
        write(a.out/'bootstrap.csv',bootstrap(merged,sorted({r['method'] for r in merged})))
        dump(a.out/'folds.json',folds)
    dump(a.out/'run_info.json',dict(stage=a.stage,images=len(manifest),models=MODELS,time_s=time.monotonic()-start,
                                 max_rss_kiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                 profiles={k:v.__dict__ for k,v in PROFILES.items()},config={k:v[1] for k,v in expected.items()}))
if __name__=='__main__':main()
