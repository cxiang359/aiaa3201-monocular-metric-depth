"""RGB-only candidate generation. Inputs are model predictions, never ground truth."""
import math
import numpy as np

# Provisional screening values, not fitted or frozen. Select only on development scenes.
DEFAULT = dict(coverage=.25, mad=.25, grid_mad=.30, min_scale=.5, max_scale=2.,
               conflict=.50, focal_weight=.5, depth_weight=.5, anchor=.35)

def depth_candidate(main, auxiliary, aux_valid=None):
    a,b=np.asarray(main),np.asarray(auxiliary)
    if a.shape != b.shape or a.ndim!=2: raise ValueError('expected equal HxW depth arrays')
    ok=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    if aux_valid is not None:
        aux_valid=np.asarray(aux_valid,dtype=bool)
        if aux_valid.shape!=a.shape: raise ValueError('bad auxiliary mask')
        ok &= aux_valid
    def stable(v):
        with np.errstate(invalid='ignore', divide='ignore'):
            log=np.log(v)
            edge=np.ones(v.shape,bool)
            edge[1:,:] &= (abs(np.diff(log,axis=0))<=.20)
            edge[:,1:] &= (abs(np.diff(log,axis=1))<=.20)
            edge[:-1,:] &= (abs(np.diff(log,axis=0))<=.20)
            edge[:,:-1] &= (abs(np.diff(log,axis=1))<=.20)
        return edge
    ok &= stable(a)&stable(b)
    if not ok.any(): return None
    delta=np.zeros(a.shape,dtype=np.float64);delta[ok]=np.log(b[ok].astype('float64'))-np.log(a[ok].astype('float64'))
    center=float(np.median(delta[ok]))
    medians=[]
    for ix in np.array_split(np.arange(a.shape[0]),4):
        for iy in np.array_split(np.arange(a.shape[1]),4):
            cells=np.ix_(ix,iy); valid=ok[cells]
            if valid.sum()>=max(4,valid.size*.15): medians.append(float(np.median(delta[cells][valid])))
    return dict(scale=math.exp(center),coverage=float(ok.mean()),mad=float(np.median(abs(delta[ok]-center))),
                grid_mad=float(np.median(abs(np.array(medians)-center))) if len(medians)>=4 else math.inf)

def focal_candidate(hplus_px, auxiliary_px):
    if not all(math.isfinite(v) and v>0 for v in (hplus_px,auxiliary_px)): return None
    return auxiliary_px/hplus_px

def methods(focal, depth, cfg=None):
    c=dict(DEFAULT,**(cfg or {})); valid=lambda x:x is not None and math.isfinite(x) and x>0
    d=depth['scale'] if depth else None
    result={}
    if valid(focal): result['E3_focal']=float(focal)
    if valid(d): result['E4_depth']=float(d)
    # Fixed controls evaluated on the same images as adaptive. Missing candidate defaults to 1.
    f1=focal if valid(focal) else 1.
    d1=d if valid(d) else 1.
    result['E5_simple_mean']=(f1+d1)/2
    result['E5_fixed_weight']=math.exp(.65*math.log(f1)+.35*math.log(d1))
    eligible=[]
    in_bounds=lambda x:valid(x) and c['min_scale']<=x<=c['max_scale']
    if in_bounds(focal): eligible.append((focal,c['focal_weight']))
    if in_bounds(d) and depth['coverage']>=c['coverage'] and depth['mad']<=c['mad'] and depth['grid_mad']<=c['grid_mad']:
        eligible.append((d,c['depth_weight']*depth['coverage']/(1+depth['mad']+depth['grid_mad'])))
    total=sum(w for _,w in eligible)
    result['E5_adaptive_no_conflict_fallback']=math.exp(sum(w*math.log(s) for s,w in eligible)/(c['anchor']+total))
    if not eligible: reason='no_reliable_candidate'
    elif len(eligible)==2 and abs(math.log(eligible[0][0]/eligible[1][0]))>c['conflict']: reason='conflict'
    else: reason=''
    result['E5_adaptive']=1. if reason else result['E5_adaptive_no_conflict_fallback']
    return result, reason

if __name__=='__main__':
    a=np.ones((40,40));d=depth_candidate(a,a*1.2)
    assert abs(d['scale']-1.2)<1e-10 and d['coverage']==1
    m,reason=methods(1.1,d); assert m['E3_focal']==1.1 and not reason and 1<m['E5_adaptive']<1.2
    m,reason=methods(1.2,None); assert m['E3_focal']==1.2 and 'E4_depth' not in m and not reason
    m,reason=methods(.55,d); assert reason=='conflict' and m['E5_adaptive']==1
    m,reason=methods(None,None); assert reason=='no_reliable_candidate' and m['E5_fixed_weight']==1
    print('PASS independent E3/E4, simple mean, fixed weighting and adaptive fallback')
