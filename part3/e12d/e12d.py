"""Frozen E12d inference on three original-resolution RGB-model caches."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import fusion

MODELS = ('hplus', 'moge', 'student')

def valid(z, mask):
    return np.asarray(mask, dtype=bool) & np.isfinite(z) & (z > 0)

def choose(h, hv, s, sv, base):
    bv = valid(base, hv)
    use_student = np.count_nonzero(~sv) < np.count_nonzero(~bv)
    main, good, aux, aux_good = (s, sv, h, hv) if use_student else (base, bv, s, sv)
    filled = ~good & aux_good
    return np.where(filled, aux, main), good | filled, filled, use_student, bv

def fuse(h, m, s, cfg):
    h, hm, hf = h
    m, mm, _ = m
    s, sm, sf = s
    h, m, s = (np.asarray(x, dtype=np.float64) for x in (h,m,s))
    if h.ndim != 2 or any(x.shape != h.shape for x in (m,s,hm,mm,sm)):
        raise ValueError('Model depth and mask shapes must match the original image')
    hv,mv,sv = (valid(z,q) for z,q in ((h,hm),(m,mm),(s,sm)))
    scales, why = fusion.methods(fusion.focal_candidate(hf,sf),
                                 fusion.depth_candidate(h,m,mv), cfg)
    scale = scales['E5_adaptive']
    base = h * scale
    depth, mask, fill, use_student, bv = choose(h,hv,s,sv,base)
    diag = dict(branch='student' if use_student else 'scaled_hplus',
                scale=scale, scale_fallback=why, filled=int(fill.sum()),
                hplus_raw_invalid=int((~hv).sum()), scaled_hplus_invalid=int((~bv).sum()),
                student_invalid=int((~sv).sum()), output_invalid=int((~mask).sum()))
    return depth, mask, base, diag

def file_sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def cache_inputs(rgb, paths, lock):
    digest = file_sha(rgb)
    with Image.open(rgb) as im:
        shape = im.size[::-1]
    result = []
    for model, path in zip(MODELS,paths,strict=True):
        with np.load(path,allow_pickle=False) as x:
            d, q, f = x['depth'], x['mask'], float(x['focal_px'])
            if (d.shape != shape or q.shape != shape or str(x['rgb_sha256']) != digest
                or str(x['config_sha256']) != lock['models'][model]['config_sha256']
                or not np.isfinite(f) or f <= 0):
                raise ValueError(f'Incompatible cache: {model} {path}')
            result.append((d,q,f))
    return result

def selftest(cfg):
    z=np.array([[2.,np.inf],[np.nan,-1.]])
    s=np.array([[7.,3.],[0.,4.]])
    q=np.ones(z.shape,dtype=bool)
    out,mask,fill,sw,_=choose(z,valid(z,q),s,valid(s,q),z)
    assert sw and np.array_equal(out,s) and mask.sum()==3 and not fill.any()
    z[1,1]=2.
    s[0,0]=0.
    out,mask,fill,sw,_=choose(z,valid(z,q),s,valid(s,q),z)
    assert not sw and fill.sum()==1 and out[0,1]==3. and np.isnan(out[1,0])
    z=np.array([[2.,4.],[6.,8.]])
    out,mask,base,diag=fuse((z,q,100.),(z,np.zeros_like(q),100.),(z,q,500.),cfg)
    assert np.array_equal(out,z) and np.array_equal(base,z) and mask.all()
    assert diag['scale_fallback']=='no_reliable_candidate' and diag['branch']=='scaled_hplus'
    z=np.array([[np.inf,4.],[6.,8.]])
    s=np.array([[3.,0.],[6.,8.]])
    out,mask,fill,sw,_=choose(z,valid(z,q),s,valid(s,q),z)
    assert not sw and fill.sum()==1 and out[0,0]==3. and mask.all()
    print('PASS frozen E12d: strict tie, single-side repair, both-invalid, invalid numerics, scale fallback')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('selftest','cache'))
    p.add_argument('--lock',type=Path,default=Path(__file__).with_name('frozen_config.json'))
    for key in ('rgb',*MODELS,'out'):
        p.add_argument('--'+key,type=Path)
    a=p.parse_args();lock=json.loads(a.lock.read_text())
    if a.mode=='selftest':
        selftest(lock['fusion']);return
    if not all((a.rgb,a.hplus,a.moge,a.student,a.out)):
        p.error('cache mode requires RGB, all three caches and output .npz')
    if a.out.suffix!='.npz' or a.out.exists(): p.error('output must be a new .npz path')
    vals=cache_inputs(a.rgb,[a.hplus,a.moge,a.student],lock)
    depth,mask,_,diag=fuse(*vals,lock['fusion'])
    with a.out.open('xb') as f:
        np.savez_compressed(f,depth=depth,mask=mask,diagnostics_json=json.dumps(diag,sort_keys=True))

if __name__=='__main__': main()
