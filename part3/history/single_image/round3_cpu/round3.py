"""Sherry CPU round 3. Prediction hashes are sealed before scoring."""
import argparse, csv, json, os, resource, sys, time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from dataclasses import replace
import numpy as np

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score','selftest'))
    for k in ('map','cache','rgb','round2','out','depth'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--phase',choices=('replica','full'),default='full')
    a=p.parse_args()
    if not a.round2: p.error('--round2 is required')
    sys.path[:0]=[str((a.round2/'round2_cpu').resolve()),str((a.round2/'repro').resolve())]
    global b,r,fusion,load_truth
    import run_round2 as b, repair as r, fusion
    from pilot_cpu import parse_depth
    def load_truth(archive,meta):
        z=parse_depth(archive.read(meta['depth']))
        return z,None,np.isfinite(z)&(z>=.001)&(z<=1000.)
    if a.stage=='selftest':
        selftest(); return
    if not all((a.map,a.cache,a.rgb,a.out)): p.error('map, cache, rgb and out are required')
    if (a.stage=='score') != bool(a.depth): p.error('only score accepts (and requires) depths')
    if Path('/dev/nvidia0').exists() or any(p.read_text().strip()=='0x10de' for p in Path('/sys/class/drm').glob('card*/device/vendor')):
        p.error('GPU detected')
    go(a)

def student_holes(s,h,sv,hv):
    return np.where(~sv&hv,h,s)

def generate(arrays,fold,full):
    (h,hv,hf,_),(m,mv,_,_),(s,sv,sf,_)=arrays
    hv,mv,sv=r.valid(h,hv),r.valid(m,mv),r.valid(s,sv)
    sm,_=fusion.methods(fusion.focal_candidate(hf,sf),fusion.depth_candidate(h,m,mv))
    base=h*sm['E5_adaptive']; bv=r.valid(base,hv)
    switch=int((~sv).sum())<int((~bv).sum())
    branch='student' if switch else 'e10'
    ps,pe=b.PROFILES[fold['E8_finite']],b.PROFILES[fold['E10_full']]
    fill=student_holes(s,h,sv,hv)
    direct=r.e7(base,bv,s,sv,m,mv,pe,'direct')[0]
    aux,both,fin,_=r.condition(base,bv,s,sv,m,mv,ps,False)
    e8=direct.copy(); e8[fin]=aux[fin]
    e10=r.local(base,bv,s,sv,m,mv,pe)[0]
    def row(name,d,main,ok,route='fixed'):
        return name,d,main,ok,route,int((~sv).sum()),int((~bv).sum())
    yield row('E0_H+',h,h,hv)
    yield row('E0_MoGe',m,m,mv)
    yield row('E0_Student_PointMap',s,s,sv)
    yield row('E5_adaptive',base,base,bv)
    yield row('E6_select',s if switch else base,s if switch else base,sv if switch else bv,branch)
    yield row('E7_direct',direct,base,bv)
    yield row('E8_finite',e8,base,bv)
    yield row('E10_full',e10,base,bv)
    yield row('X_student_primary',fill,s,sv)
    for name,(yes,no) in dict(E12a=(s,e8),E12b=(fill,e8),E12c=(fill,e10),E12d=(fill,direct),E12e=(fill,base)).items():
        yield row(name,yes if switch else no,s if switch else base,sv if switch else bv,branch)
    if not full: return
    # A priori fixed reference for new candidates, distinct from the Round 2 replica.
    # Training-fold model selection never consumes profiles fitted using a held family.
    p=r.Profile()
    aux,both,fin,_=r.condition(base,bv,s,sv,m,mv,p,False)
    fixed=base.copy(); fixed[~bv&both]=aux[~bv&both]
    fixed[fin]=np.exp((1-p.mix)*np.log(base[fin])+p.mix*np.log(aux[fin]))
    near=(r.mean5(hv)>=.72) & (r.mean5(r.agree(h,m,hv,mv,p.aux_tol))>=.52)
    support=(r.mean5(hv)>=.72)
    consensus=r.agree(h,m,hv,mv,p.aux_tol)
    e11n=student_holes(s,h,sv,hv&support)
    e11c=student_holes(s,h,sv,consensus)
    e11b=student_holes(s,h,sv,near&consensus)
    yield row('E11_neighbor',e11n,s,sv)
    yield row('E11_consensus',e11c,s,sv)
    yield row('E11_both',e11b,s,sv)
    yield row('select_only_fixed',s if switch else base,s if switch else base,sv if switch else bv,branch)
    yield row('local_only_fixed',fixed,base,bv)
    yield row('E12c_fixed',fill if switch else fixed,s if switch else base,sv if switch else bv,branch)
    # E13 uses two distinct auxiliary models; no duplicate H+ vote.
    saux,sboth,sfin,_=r.condition(s,sv,h,hv,m,mv,p,False)
    s13=s.copy(); s13[~sv&sboth]=saux[~sv&sboth]
    s13[sfin]=np.exp((1-p.mix)*np.log(s[sfin])+p.mix*np.log(saux[sfin]))
    yield row('E13',s13 if switch else fixed,s if switch else base,sv if switch else bv,branch)
    only_hi=fin & (base>aux)
    t=replace(p,aux_tol=.24,discrepancy=.85,support=.76)
    _,_,strict,_=r.condition(base,bv,s,sv,m,mv,t,False)
    def conserve(ok):
        d=base.copy(); d[~bv&both]=aux[~bv&both]
        d[ok]=np.exp((1-p.mix)*np.log(base[ok])+p.mix*np.log(aux[ok]))
        return d
    e14h,e14s=conserve(only_hi),conserve(strict)
    for name,yes,no in (('E14_high',fill,e14h),('E14_strict',fill,e14s),
                        ('E15_neighbor_high',e11n,e14h),('E15_consensus_strict',e11c,e14s)):
        yield row(name,yes if switch else no,s if switch else base,sv if switch else bv,branch)

def selftest():
    assert not r.valid(np.array([0.,np.inf,np.nan,-1.])).any()
    shaped=lambda x: np.full((8,8),x)
    pack=lambda h,m,s:[(shaped(x),np.ones((8,8),bool),100.,{}) for x in (h,m,s)]
    fold=dict(E8_finite='default',E10_full='default')
    for h,m,s,branch in ((np.inf,3.,3.,'student'),(2.,3.,np.inf,'e10'),(2.,3.,3.,'e10'),(np.inf,np.inf,np.inf,'e10')):
        q={v[0]:v for v in generate(pack(h,m,s),fold,True)}
        assert q['E12c'][4]==branch
        assert b.same(q['E12c'][1],q['X_student_primary' if branch=='student' else 'E10_full'][1]).all()
    assert np.isposinf(student_holes(np.array([np.inf]),np.array([np.nan]),np.array([False]),np.array([False]))[0])
    print('selftest passed: masks/ties/all valid/all invalid/unreliable candidates')

def go(a):
    t=time.monotonic(); a.out.mkdir(parents=True,exist_ok=True)
    r2=a.round2/'results'; full=a.phase=='full'
    manifest=b.table(a.map); folds=json.loads((r2/'folds.json').read_text())
    by_id={i:x['chosen'] for x in folds for i in x['validation_images']}
    assert set(by_id)=={v['image_id'] for v in manifest}
    expect={m:b.locked_config(a.cache,m) for m in b.MODELS}
    assert {k:v[1] for k,v in expect.items()}==json.loads((a.round2/'round2_cpu/pinned_configs.json').read_text())
    prior_audit={(x['opaque'],x['model']):x for x in b.read(r2/'cache_audit.csv')}
    past={} if a.stage=='predict' else {(x['image_id'],x['method']):x for x in b.read(r2/'per_image.csv')}
    truth=None
    keys=('opaque','method','prediction_sha256')
    sealed={} if a.stage=='predict' else {(x['opaque'],x['method']):x[keys[2]] for x in b.read(a.out/'prediction_hashes.csv')}
    hashes=[]; scored=[]; caps=[]; band=[]; audits=[]; checks=[]
    for i,meta in enumerate(manifest):
        op=meta['opaque']; img=meta['image_id']
        arr=b.pixels(op,a.cache,a.rgb,expect)
        for _,_,_,audit in arr:
            old=prior_audit[(op,audit['model'])]
            assert all(str(audit[k])==old[k] for k in ('rgb_sha256','config_sha256','width','height'))
        candidates=generate(arr,by_id[img],full)
        if a.stage=='score':
            if truth is None: truth=ZipFile(a.depth)
            z,_,gt=load_truth(truth,meta)
            gt=gt&(z>=.001)&(z<=1000.)
            masks={cap:gt&(z<=cap) for cap in (100.,200.,500.,1000.)}
            bands=[(lo,hi,gt&(z>lo)&(z<=hi)) for lo,hi in ((0,10),(10,50),(50,100),(100,200),(200,500),(500,1000))]
            _,base_err=b.qual_scores(arr[2][0],z,gt,1000.)
        for name,d,main,good,route,ns,nh in candidates:
            digest=b.fingerprint(d)
            if a.stage=='predict':
                hashes.append(dict(zip(keys,(op,name,digest))))
                continue
            assert sealed[(op,name)]==digest,(op,name)
            hashes.append(dict(zip(keys,(op,name,digest))))
            row={k:meta[k] for k in ('opaque','image_id','family','sequence')}
            row.update(method=name,branch=route,student_invalid=ns,hplus_invalid=nh)
            met,err=b.qual_scores(d,z,gt,1000.)
            changed=~b.same(d,main); loc=changed[gt]
            _,before=b.qual_scores(main,z,gt,1000.)
            delta=before-err
            def correct(pred):
                x=np.clip(np.nan_to_num(pred[gt],nan=.001,posinf=1000,neginf=.001),.001,1000)
                y=z[gt]; return np.maximum(x/y,y/x)<1.25
            good0,good1=correct(main),correct(d)
            score_row=dict(**row,**met,changed_pixels=int(changed.sum()),invalid_filled=int((~good&changed&r.valid(d)).sum()),
                 finite_revised=int((good&changed).sum()),gt_pixels=int(gt.sum()),fixed_pixels=int((loc&~good0&good1).sum()),
                 spoiled_pixels=int((loc&good0&~good1).sum()),repaired_error=float(np.maximum(delta[loc],0).sum()),
                 introduced_error=float(np.maximum(-delta[loc],0).sum()),student_absrel_gain=float(np.mean(base_err-err)))
            scored.append(score_row)
            old=past.get((img,name))
            if old:
                diff=max(abs(met[k]-float(old[k])) for k in b.METRICS)
                assert diff<1e-10,(img,name,diff)
                checks.append(dict(image_id=img,method=name,max_abs_diff=diff))
            # Index only valid truth pixels once. Do not recompute invalid counts for
            # sensitivity metrics where only continuous/threshold metrics are reported.
            zv=z[gt].astype('float64')
            dv=d[gt]
            def smets(y,x):
                return dict(absrel=float(np.mean(np.abs(x-y)/y)),
                            delta1=float(np.mean(np.maximum(x/y,y/x)<1.25)),
                            rmse=float(np.sqrt(np.mean((x-y)**2))))
            fixed_pos=zv<=100.
            for cap,mask in masks.items():
                pos=zv<=cap
                dc=np.clip(np.nan_to_num(dv,nan=.001,posinf=cap,neginf=.001),.001,cap)
                for proto,pp in [('joint',pos),('fixed_truth_100m',fixed_pos)]:
                    if pp.any():
                        vals={k:met[k] for k in b.METRICS} if proto=='joint' and cap==1000. else smets(zv[pp],dc[pp])
                        caps.append(dict(**row,protocol=proto,cap_m=cap,pixels=int(pp.sum()),**vals))
            for lo,hi,mm in bands:
                pp=(zv>lo)&(zv<=hi)
                if pp.any(): band.append(dict(**row,lo=lo,hi=hi,pixels=int(pp.sum()),**smets(zv[pp],dc[pp])))
        if (i+1)%20==0: print(a.stage,i+1,flush=True)
    if truth: truth.close()
    if a.stage=='predict': b.write(a.out/'prediction_hashes.csv',hashes)
    else:
        assert len(sealed)==len(hashes)
        finalize(a,manifest,scored,caps,band,checks,folds)
    b.dump(a.out/(a.stage+'_info.json'),dict(phase=a.phase,images=len(manifest),time_s=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(a.stage,'complete',flush=True)

def finalize(a,images,scored,caps,band,checks,folds):
    selected={}
    training=[]
    methods=('E12c_fixed','E14_high','E14_strict','E15_neighbor_high','E15_consensus_strict')
    if a.phase=='full':
        simple=['E12c_fixed','X_student_primary','E11_neighbor','E11_consensus','E11_both','E13',*methods[1:]]
        for f in sorted({r['family'] for r in images}):
            obj={m:tuple(b.agg([r for r in scored if r['family']!=f and r['method']==m],k,'sequence')*sign for k,sign in [('absrel',1),('delta1',-1),('rmse',1)]) for m in simple}
            # Single fixed small grid, compared to fixed E12c; only combine modules
            # whose corresponding standalone comparisons improve at least four train families.
            def wins(a,bm):
                aa=[r for r in scored if r['family']!=f and r['method']==a]
                bb=[r for r in scored if r['family']!=f and r['method']==bm]
                return sum(np.mean([r['absrel'] for r in aa if r['family']==g])<np.mean([r['absrel'] for r in bb if r['family']==g]) for g in sorted({r['family'] for r in aa}))
            gate={'E15_neighbor_high':wins('E11_neighbor','X_student_primary')>=4 and wins('E14_high','E12c_fixed')>=4,
                  'E15_consensus_strict':wins('E11_consensus','X_student_primary')>=4 and wins('E14_strict','E12c_fixed')>=4}
            eligible=[m for m in methods if gate.get(m,True)]
            picked=min(eligible,key=lambda m:(obj[m],methods.index(m)))
            selected[f]=picked
            for m,val in obj.items():
                training.append(dict(held_family=f,method=m,train_absrel=val[0],train_delta1=-val[1],train_rmse=val[2],eligible=m in eligible,chosen=m==picked))
        def extend(rs):
            rs.extend([{**q,'method':'E15_fold_selected','selected_method':q['method']} for q in rs if q['method']==selected[q['family']]])
        for rr in (scored,caps,band): extend(rr)
        b.write(a.out/'candidate_selection.csv',training)
    for x in scored: x.setdefault('selected_method',x['method'])
    b.write(a.out/'per_image.csv',scored)
    for x in scored: assert x['image_id'] and x['method']
    fields=('image_id','branch','method','student_invalid','hplus_invalid','invalid_filled','finite_revised','fixed_pixels','spoiled_pixels','repaired_error','introduced_error','selected_method')
    b.write(a.out/'branch_audit.csv',[{k:r[k] for k in fields} for r in scored])
    b.write(a.out/'baseline_checks.csv',checks)
    b.dump(a.out/'folds.json',dict(previous_folds=folds,new_choices=selected,objective='sequence AbsRel then delta1 then RMSE; predefined simple order',formal_holdout_accessed=False))
    summary=[]; sensitivity=[]; ranges=[]; fam=[]; diffs=[]
    base={r['image_id']:r for r in scored if r['method']=='E0_Student_PointMap'}
    sets={'sequence':'sequence','image':'image_id','family':'family'}
    def agg(rs,k): return {kk:b.agg(rs,k,col) for kk,col in sets.items()}
    def append(dest,key,rs):
        if not rs:return
        dest.extend(dict(**key,aggregation=lab,images=len(rs),**{k:b.agg(rs,k,col) for k in b.METRICS}) for lab,col in sets.items())
    all_methods=sorted({r['method'] for r in scored})
    families=sorted({r['family'] for r in images})
    for m in all_methods:
        cur=[r for r in scored if r['method']==m]
        assert len(cur)==124 and len({r['image_id'] for r in cur})==124
        for omit in ['',*families]: append(summary,dict(method=m,omitted=omit),[r for r in cur if r['family']!=omit])
        for family in families: append(fam,dict(method=m,family=family),[r for r in cur if r['family']==family])
        cb=[r for r in caps if r['method']==m]
        for tag in ('joint','fixed_truth_100m'):
            for cap in (100.,200.,500.,1000.): append(sensitivity,dict(method=m,protocol=tag,cap_m=cap),[r for r in cb if r['protocol']==tag and r['cap_m']==cap])
        cd=[r for r in band if r['method']==m]
        for lo,hi in sorted({(r['lo'],r['hi']) for r in cd}): append(ranges,dict(method=m,lo=lo,hi=hi),[r for r in cd if r['lo']==lo and r['hi']==hi])
        g=[base[r['image_id']]['absrel']-r['absrel'] for r in cur]
        worst=sorted(cur,key=lambda r:-r['absrel'])[:3]
        diffs.append(dict(method=m,better=sum(v>1e-10 for v in g),tied=sum(abs(v)<=1e-10 for v in g),worse=sum(v< -1e-10 for v in g),
              worst_ids=';'.join(r['image_id'] for r in worst),worst3_fraction=sum(r['absrel'] for r in worst)/max(1e-30,sum(r['absrel'] for r in cur))))
    for name,rows in [('summary',summary),('per_family',fam),('cap_sensitivity',sensitivity),('distance_bands',ranges),('paired_counts',diffs),('bootstrap',b.bootstrap(scored,all_methods))]:
        b.write(a.out/(name+'.csv'),rows)

if __name__=='__main__': cli()

