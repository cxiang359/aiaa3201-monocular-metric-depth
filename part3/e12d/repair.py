"""Pure prediction functions: no filesystem, dataset identifier, or truth inputs."""
from dataclasses import dataclass
import numpy as np
def mean5(mask):
    pad=np.pad(mask,2,mode='edge').astype(np.int32)
    ps=np.pad(pad,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    return (ps[5:,5:]-ps[:-5,5:]-ps[5:,:-5]+ps[:-5,:-5])/25.

@dataclass(frozen=True)
class Profile:
    aux_tol: float = .30
    discrepancy: float = .70
    support: float = .60
    mix: float = .75
    ratio_min_overlap: float = .20
    ratio_max_mad: float = .30

def valid(d, mask=None):
    good=np.isfinite(d)&(d>0)
    return good if mask is None else good & mask

def log_safe(d, ok):
    return np.log(np.where(ok,d,1.))

def agree(a,b,ao,bo,tol):
    return ao&bo&(np.abs(log_safe(a,ao)-log_safe(b,bo))<=tol)

def ratio(main, aux, ok, p):
    """Estimate a multiplicative auxiliary-to-main scale on robust overlap only."""
    if np.count_nonzero(ok)<max(4,int(ok.size*p.ratio_min_overlap)): return None
    q=np.log(main[ok])-np.log(aux[ok]); center=np.median(q)
    if np.median(np.abs(q-center))>p.ratio_max_mad: return None
    scale=float(np.exp(center))
    return scale if .50<=scale<=2. else None

def condition(main, good, student, sv, moge, mv, p, aligned):
    """Use auxiliary-model agreement and coherent neighboring discrepancy."""
    sa,ma=student,moge
    both=agree(student,moge,sv,mv,p.aux_tol)
    if aligned:
        s=ratio(main,student,good&both,p)
        m=ratio(main,moge,good&both,p)
        if s is None or m is None:
            return student,np.zeros_like(both),np.zeros_like(both),False
        sa,ma=student*s,moge*m
        both=agree(sa,ma,sv,mv,p.aux_tol)
    sl,ml=log_safe(sa,sv),log_safe(ma,mv)
    aux=np.exp((sl+ml)*.5)
    d=log_safe(main,good)-log_safe(aux,both)
    positive=good&both&(d>p.discrepancy)
    negative=good&both&(d< -p.discrepancy)
    # Coherent anomalies, not just isolated depth-edge differences.
    stable=(positive&(mean5(positive)>=p.support)
            |negative&(mean5(negative)>=p.support))
    return aux,both,stable,True

def e7(main, good, student, sv, moge, mv, p, mode):
    if mode=='direct': return np.where(~good&sv,student,main),''
    both=agree(student,moge,sv,mv,p.aux_tol)
    if mode=='strict': return np.where(~good&both,student,main),''
    scale=ratio(main,student,good&both,p)
    if scale is None: return main.copy(),'overlap_unreliable'
    return np.where(~good&both,student*scale,main),''

def local(main, good, student, sv, moge, mv, p, *, aligned=False):
    aux,both,finite,success=condition(main,good,student,sv,moge,mv,p,aligned)
    if not success: return main.copy(),'overlap_unreliable'
    out=main.copy()
    out[~good&both]=aux[~good&both]
    # Index only finite contributors. Zero times infinity is never evaluated.
    out[finite]=np.exp((1-p.mix)*np.log(main[finite])+p.mix*np.log(aux[finite]))
    return out,''

def predictions(h,m,s,hv,mv,sv,base,p):
    """Emit (prediction, unmodified reference, reason) for each CPU variant."""
    hv,mv,sv=valid(h,hv),valid(m,mv),valid(s,sv)
    bv=valid(base,hv)
    switch=np.count_nonzero(~sv)<np.count_nonzero(~bv)
    yield 'E6_select',s.copy() if switch else base.copy(),base,'student_fewer_invalid' if switch else 'keep_e5'
    outputs={}
    for mode in ('direct','strict','aligned'):
        tup=e7(base,bv,s,sv,m,mv,p,mode);outputs[mode]=tup
        yield 'E7_'+mode,tup[0],base,tup[1]
    # Leave every valid E5 pixel unchanged unless both model and local checks pass.
    aux,both,finite,_=condition(base,bv,s,sv,m,mv,p,False)
    d=outputs['direct'][0].copy();d[finite]=aux[finite]
    yield 'E8_finite',d,base,''
    d,why=local(h,hv,s,sv,m,mv,p)
    yield 'E9_local',d,h,why
    d,why=local(base,bv,s,sv,m,mv,p)
    yield 'E10_full',d,base,why
    d,why=local(base,bv,s,sv,m,mv,p,aligned=True)
    yield 'X_aligned_local',d,base,why
    # Complementary test: keep Student wherever it is valid, fill from H+ only.
    yield 'X_student_primary',np.where(~sv&hv,h,s),s,''
