import argparse
import csv
import io
import json
import random
import re
import struct
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

SEED = 1207
# Diagnostic synthetic dataset defaults. Do not claim Apple protocol equivalence.
MIN_DEPTH = 0.001
MAX_DEPTH = 1000.

def oracle(pred, gt):
    ratio = pred / gt
    order = np.argsort(1. / ratio)
    weights = ratio[order]
    return float((1. / ratio[order])[np.searchsorted(weights.cumsum(), weights.sum() / 2.)])

def metrics(pred, gt, mask):
    z = gt[mask].astype('float64')
    d = np.asarray(pred)[mask].astype('float64')
    bad = ~np.isfinite(d) | (d <= 0)
    # Keep the truth mask fixed. Positive infinity maps to max; missing/negative to min.
    d = np.clip(np.nan_to_num(d, nan=MIN_DEPTH, posinf=MAX_DEPTH, neginf=MIN_DEPTH), MIN_DEPTH, MAX_DEPTH)
    if not z.size:
        raise ValueError('empty scoring mask')
    return dict(absrel=float(np.mean(abs(d-z)/z)), delta1=float(np.mean(np.maximum(d/z,z/d)<1.25)),
                rmse=float(np.sqrt(np.mean((d-z)**2))), bad_pixels=int(bad.sum()))

def clipped_oracle(pred, gt, mask):
    # Exact breakpoint sweep: clip(s*d, min, max) makes AbsRel piecewise linear in s.
    d, z = pred[mask].astype('float64'), gt[mask].astype('float64')
    good = np.isfinite(d) & (d>0)
    d, z = d[good], z[good]
    if not len(d):
        return 1.
    raw = oracle(d,z)
    bp = np.concatenate((MIN_DEPTH / d, z / d, MAX_DEPTH / d))
    dr = d/z
    ds = np.concatenate((-dr, 2*dr, -dr))
    order = np.argsort(bp, kind='stable')
    x, ds = bp[order], ds[order]
    slopes = np.cumsum(ds, dtype=np.float64)
    objective = np.r_[0., np.cumsum(np.diff(x)*slopes[:-1], dtype=np.float64)]
    candidate = float(x[np.argmin(objective)])
    candidates = (1., raw, candidate)
    return min(candidates,key=lambda s: metrics(pred*s,gt,mask)['absrel'])

def parse_camera(data):
    if len(data)!=172 or data[:4]!=struct.pack('<f',202021.25):
        raise ValueError('bad Sintel .cam')
    return np.frombuffer(data, '<f8',count=9,offset=4).reshape(3,3)

def parse_depth(data):
    if len(data)<12 or data[:4]!=struct.pack('<f',202021.25):
        raise ValueError('bad Sintel .dpt')
    w,h=struct.unpack_from('<ii',data,4)
    if not (0<w<=10000 and 0<h<=10000 and len(data)==12+4*w*h):
        raise ValueError('bad Sintel depth dimensions')
    return np.frombuffer(data, '<f4', offset=12).reshape(h,w)

def keyed(zf, ext, render=None):
    out={}
    for name in zf.namelist():
        parts=Path(name).parts
        m=re.fullmatch(r'frame_(\d+)\.' + ext, parts[-1], re.I)
        if not m or len(parts)<2 or (render and render not in parts[:-2]):
            continue
        key=(parts[-2],int(m[1]))
        if key in out:
            raise ValueError(f'duplicate {key}: {name}')
        out[key]=name
    return out

def family(scene):
    return re.sub(r'[_-]\d+$','',scene)

def spread(count, n):
    return np.linspace(0,count-1,min(n,count),dtype=int).tolist()

def split(rgb, depth, cams, screen_n=6):
    keys=sorted(set(rgb)&set(depth)&set(cams))
    groups=defaultdict(lambda:defaultdict(list))
    for scene,frame in keys: groups[family(scene)][scene].append(frame)
    families=sorted(groups)
    if len(families)<3: raise ValueError('too few independent scene families')
    random.Random(SEED).shuffle(families)
    ndev=min(len(families)-1,max(1,round(2*len(families)/3)))
    dev=set(families[:ndev])
    screen=set()
    expanded=set()
    for g in families[:min(screen_n,ndev)]:
        scene=sorted(groups[g])[0]
        frames=groups[g][scene][:50]
        screen.update((scene,frames[j]) for j in spread(len(frames),5))
    for g in sorted(dev):
        pool=[(s,f) for s,frames in sorted(groups[g].items()) for f in frames[:50]]
        expanded.update(pool[j] for j in spread(len(pool),min(15,max(1,150//ndev))))
    expanded.update(screen)
    return [dict(image_id=f'{s}/{f:04}',family=family(s),sequence=s,frame=f,render='Final',
                 group='dev' if family(s) in dev else 'holdout',screen=int((s,f) in screen),
                 expanded=int((s,f) in expanded),formal=int(f in groups[family(s)][s][:50]),
                 rgb=rgb[s,f],depth=depth[s,f],camera=cams[s,f]) for s,f in keys]

def writecsv(path,rows):
    if not rows: raise ValueError('no rows for '+str(path))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def load_truth(zf,row):
    z=parse_depth(zf.read(row['depth']))
    k=parse_camera(zf.read(row['camera']))
    return z,k,(np.isfinite(z)&(z>=MIN_DEPTH)&(z<=MAX_DEPTH))

def prepare(args):
    with ZipFile(args.rgb) as rz, ZipFile(args.depth) as dz:
        rgb, dep, cam=keyed(rz,'png','final'),keyed(dz,'dpt'),keyed(dz,'cam')
        rows=split(rgb,dep,cam)
        out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
        writecsv(out/'manifest.csv',rows)
        # Export pixel-only opaque filenames for models; no truth or scene path embedded.
        selection=args.selection
        if selection=='holdout':
            screen=[r for r in rows if r['group']=='holdout' and r['formal']]
        else:
            screen=[r for r in rows if r[selection]]
        export=out/(selection+'_rgb'); export.mkdir(exist_ok=True)
        random.Random(SEED+1).shuffle(screen)
        mapping=[]
        for i,r in enumerate(screen):
            im=Image.open(io.BytesIO(rz.read(r['rgb']))).convert('RGB')
            z,k,mask=load_truth(dz,r)
            if im.size!=z.shape[::-1] or not np.isfinite(k).all() or not (k[0,0]>0 and k[1,1]>0) or not mask.any():
                raise ValueError(f'RGB/depth/camera mismatch: {r["image_id"]}')
            opaque=f'{i:04}.png'
            # Creating a plain image strips copied metadata from the source PNG.
            Image.fromarray(np.asarray(im)).save(export/opaque)
            mapping.append({**r,'opaque':opaque})
            if i==0:
                log=np.zeros_like(z); log[mask]=np.log(z[mask])
                edges=np.zeros(z.shape,bool)
                edges[:-1] |= (abs(log[1:]-log[:-1])>.15)&mask[1:]&mask[:-1]
                edges[:,:-1] |= (abs(log[:,1:]-log[:,:-1])>.15)&mask[:,1:]&mask[:,:-1]
                overlay=np.array(im);overlay[edges]=[255,70,35]
                Image.fromarray(overlay).save(out/('alignment.png' if selection=='screen' else selection+'_alignment.png'))
        writecsv(out/(selection+'_map.csv'),mapping)
        print(json.dumps(dict(rgb=len(rgb),depth=len(dep),camera=len(cam),paired=len(rows),screen=len(screen),
              expanded=sum(r['expanded'] for r in rows),families=len({r['family'] for r in rows}),
              holdout_families=len({r['family'] for r in rows if r['group']=='holdout'}))))

def evaluate(args):
    pairs=list(csv.DictReader(open(args.map,newline='')))
    rows=[]
    from fusion import depth_candidate, focal_candidate, methods as fusion_methods
    cfg=json.loads(Path(args.fusion_config).read_text()) if args.fusion_config else None
    if args.fusion and any(r['group']!='dev' for r in pairs) and not cfg:
        raise ValueError('held-out fusion requires frozen configuration from development only')
    with ZipFile(args.depth) as dz:
        for r in pairs:
            z,k,mask=load_truth(dz,r)
            stem=Path(r['opaque']).stem
            with np.load(Path(args.hplus)/(stem+'.npz'),allow_pickle=False) as h, np.load(Path(args.moge)/(stem+'.npz'),allow_pickle=False) as m:
                d,aux=h['depth'].astype('float64'),m['depth'].astype('float64')
                f=float(h['focal_px'])
                aux_mask=m['mask'] if 'mask' in m else None
            if d.shape!=z.shape or aux.shape!=z.shape or not np.isfinite(f) or f<=0: raise ValueError(stem)
            # E1/E2 never run on the held-out set.
            methods={'E0_H+':(d,1.),'E0_MoGe':(aux,1.)}
            if r['group']=='dev':
                s1=k[0,0]/f
                s2=clipped_oracle(d,z,mask)
                if metrics(s1*d,z,mask)['absrel']+1e-8 < metrics(s2*d,z,mask)['absrel']:
                    raise AssertionError('Oracle does not dominate E1')
                methods.update(E1_GT_FOCAL=(s1*d,s1),E2_GT_ORACLE=(s2*d,s2))
            source_focal, source_depth, fallback = None, None, ''
            if args.fusion:
                if args.focal:
                    with np.load(Path(args.focal)/(stem+'.npz'),allow_pickle=False) as candidate_focal:
                        source_focal=focal_candidate(f,float(candidate_focal['focal_px']))
                source_depth=depth_candidate(d,aux,aux_mask)
                scales,fallback=fusion_methods(source_focal,source_depth,cfg)
                # Every enabled method is scored on every same-frame input. Missing candidate means no change.
                if args.focal: scales.setdefault('E3_focal',1.)
                scales.setdefault('E4_depth',1.)
                if args.focal:
                    methods.update({name:(d*factor,factor) for name,factor in scales.items()})
                else:
                    methods.update({name:(d*factor,factor) for name,factor in scales.items() if name in ('E3_focal','E4_depth')})
            rows.extend(dict(image_id=r['image_id'],family=r['family'],sequence=r['sequence'],group=r['group'],
                             method=method,scale=s,focal_px=f,candidate_focal=source_focal,
                             candidate_depth=source_depth['scale'] if source_depth else None,
                             coverage=source_depth['coverage'] if source_depth else None,
                             fallback=(fallback if method=='E5_adaptive' else
                                       'no_valid_focal' if method=='E3_focal' and source_focal is None else
                                       'no_valid_depth' if method=='E4_depth' and source_depth is None else ''),
                             **metrics(pred,z,mask))
                        for method,(pred,s) in methods.items())
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    writecsv(out/'per_image.csv',rows)
    summary=[]
    for method in dict.fromkeys(r['method'] for r in rows):
        for group in sorted({r['group'] for r in rows if r['method']==method}):
            items=[r for r in rows if r['method']==method and r['group']==group]
            g=defaultdict(list)
            for r in items:g[r['sequence']].append(r)
            summary.append(dict(method=method,group=group,images=len(items),scenes=len(g),families=len({r['family'] for r in items}),
                absrel_image_equal=float(np.mean([r['absrel'] for r in items])),
                **{m:float(np.mean([np.mean([r[m] for r in v]) for v in g.values()])) for m in ('absrel','delta1','rmse')}))
    writecsv(out/'summary.csv',summary)
    dev={r['method']:r['absrel'] for r in summary if r['group']=='dev'}
    if all(k in dev for k in ('E0_H+','E0_MoGe','E1_GT_FOCAL','E2_GT_ORACLE')):
        b=min(dev['E0_H+'],dev['E0_MoGe'])
        print(json.dumps(dict(best_rgb_only=b,oracle_improvement_pct=100*(b-dev['E2_GT_ORACLE'])/b if b else None,
                              focal_vs_hplus_pct=100*(dev['E0_H+']-dev['E1_GT_FOCAL'])/dev['E0_H+'] if dev['E0_H+'] else None)))

def selftest():
    z=np.array([[1.,5.,10.,20.]])
    mask=z>0
    pred=z/1.7
    assert np.isclose(oracle(pred[mask],z[mask]),1.7)
    assert np.isclose(clipped_oracle(pred,z,mask),1.7)
    assert metrics(pred*1.7,z,mask)['delta1']==1
    assert metrics(np.array([[np.nan,np.inf,10.,20.]]),z,mask)['bad_pixels']==2
    rng=np.random.default_rng(1207)
    for _ in range(50):
        z=np.exp(rng.uniform(-6,6,size=(4,5))); d=np.exp(rng.uniform(-10,10,size=z.shape))
        s=clipped_oracle(d,z,z>0)
        score=metrics(d*s,z,z>0)['absrel']
        exhaustive=min(metrics(d*x,z,z>0)['absrel'] for x in np.r_[1.,MIN_DEPTH/d.ravel(),z.ravel()/d.ravel(),MAX_DEPTH/d.ravel()])
        assert score<=exhaustive+1e-8
    assert parse_depth(struct.pack('<fii2f',202021.25,2,1,1,2)).shape==(1,2)
    assert np.allclose(parse_camera(struct.pack('<f',202021.25)+np.r_[np.eye(3).ravel(),np.zeros(12)].astype('<f8').tobytes()),np.eye(3))
    fake={(s,f):'x' for s in ['a_1','a_2','b_1','b_2','c_1','d_1','e_1','f_1','g_1','h_1','i_1'] for f in range(1,51)}
    rows=split(fake,fake,fake)
    assert rows==split(fake,fake,fake)
    assert len({r['group'] for r in rows if r['family']=='a'})==1
    assert sum(r['screen'] for r in rows)==30 and all(not r['screen'] or r['expanded'] for r in rows)
    assert all(r['group']=='dev' for r in rows if r['screen'] or r['expanded'])
    print('PASS synthetic oracle (50 exhaustive comparisons), bad-pixel policy, .dpt/.cam, deterministic splits and no scene leakage')

p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
sub.add_parser('selftest').set_defaults(func=lambda _:selftest())
a=sub.add_parser('prepare');a.add_argument('--rgb',required=True);a.add_argument('--depth',required=True);a.add_argument('--out',required=True);a.add_argument('--selection',choices=['screen','expanded','holdout'],default='screen');a.set_defaults(func=prepare)
b=sub.add_parser('evaluate')
for f in ('map','depth','hplus','moge','out'): b.add_argument('--'+f,required=True)
b.add_argument('--fusion',action='store_true');b.add_argument('--focal');b.add_argument('--fusion-config');b.set_defaults(func=evaluate)
if __name__=='__main__':
    args=p.parse_args()
    args.func(args)
