"""Score sealed predictions on NYU (course protocol) and Sintel. Imports no model code.

NYU: 480x640, crop [45:471, 41:601], truth in [0.001, 10] m, predictions clipped to the same range.
Sintel: truth in [0.001, 1000] m plus depth-cap sensitivity rows.
"""
import argparse,csv,hashlib,math,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

METRICS=('absrel','delta1','rmse')
def prediction_sha(d):
    return hashlib.sha256(np.asarray(d,dtype='<f8',order='C').tobytes()).hexdigest()

def metrics(z,d,keep,cap):
    if not keep.any(): return None
    z=z[keep].astype('float64')
    d=np.clip(np.nan_to_num(d[keep].astype('float64'),nan=.001,posinf=cap,neginf=.001),.001,cap)
    return dict(zip(METRICS,(float(np.mean(abs(d-z)/z)),
            float(np.mean(np.maximum(d/z,z/d)<1.25)),float(np.sqrt(np.mean((d-z)**2))))))

def load_truth(path):
    if path.suffix=='.dpt':
        with path.open('rb') as f:
            tag=np.fromfile(f,dtype='<f4',count=1)
            w,h=np.fromfile(f,dtype='<i4',count=2)
            if len(tag)!=1 or tag[0]!=202021.25 or min(w,h)<1: raise ValueError('bad DPT header')
            z=np.fromfile(f,dtype='<f4')
        if z.size!=w*h: raise ValueError('bad DPT size')
        return z.reshape(h,w)
    return np.load(path,allow_pickle=False)

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def emit(path,data):
    if not data: raise ValueError('no report rows')
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)

def score(z,d,ds):
    if d.shape!=z.shape: raise ValueError(f'prediction and truth shapes differ: {d.shape} versus {z.shape}')
    if ds=='nyu':
        if z.shape!=(480,640): raise ValueError('NYU expects original 480x640 arrays')
        z,d=z[45:471,41:601],d[45:471,41:601]
    top=10. if ds=='nyu' else 1000.
    valid=np.isfinite(z)&(z>=.001)&(z<=top)
    yield 'main',top,int(valid.sum()),metrics(z,d,valid,top)
    if ds=='sintel':
        for cap in (100,200,500,1000):
            for protocol,keep in (('joint',valid&(z<=cap)),('fixed_truth_100m',valid&(z<=100))):
                yield protocol,cap,int(keep.sum()),metrics(z,d,keep,cap)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True,help='image_id,sequence,family,dataset,truth')
    p.add_argument('--predictions',type=Path,required=True,help='image_id,method,path,sha256; output seal generated before opening labels')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    gt=rows(a.manifest); pred=rows(a.predictions)
    ids={x['image_id'] for x in gt}; method={x['method'] for x in pred}
    paths={(x['image_id'],x['method']):x for x in pred}
    if not gt or len(ids)!=len(gt) or not method or len(paths)!=len(pred) or set(paths)!={(i,m) for i in ids for m in method}:
        raise ValueError('prediction coverage does not match manifest exactly')
    output=[]
    for r in gt:
        if r['dataset'] not in ('sintel','nyu'): raise ValueError('unknown dataset')
        z=load_truth(a.manifest.parent/r['truth'])
        for m in sorted(method):
            q=paths[r['image_id'],m]
            path=a.predictions.parent/q['path']
            if path.suffix=='.npz':
                with np.load(path,allow_pickle=False) as data: d=data['depth']
            else: d=np.load(path,allow_pickle=False)
            if prediction_sha(d)!=q['sha256']: raise ValueError(f'unsealed or changed prediction: {path}')
            for proto,cap,n,vals in score(z,d,r['dataset']):
                if vals is None:
                    if proto=='main': raise ValueError(f'no valid GT pixels: {r["image_id"]}')
                    continue
                output.append(dict(dataset=r['dataset'],image_id=r['image_id'],sequence=r['sequence'],
                    family=r['family'],method=m,protocol=proto,cap_m=cap,pixels=n,**vals))
    a.out.mkdir(parents=True,exist_ok=True)
    emit(a.out/'per_image.csv',output)
    groups=defaultdict(list)
    for r in output: groups[(r['dataset'],r['method'],r['protocol'],r['cap_m'])].append(r)
    summary=[]
    for keys,items in sorted(groups.items()):
        for weight in ('image_id','sequence','family'):
            if keys[0]=='nyu' and weight!='image_id': continue
            g=defaultdict(list)
            for q in items: g[q[weight]].append([q[k] for k in METRICS])
            vals=np.mean([np.mean(v,axis=0) for v in g.values()],axis=0)
            summary.append(dict(zip(('dataset','method','protocol','cap_m'),keys),weight=weight,
                                images=len(items),groups=len(g),**dict(zip(METRICS,map(float,vals)))))
    emit(a.out/'summary.csv',summary)
if __name__=='__main__': main()
