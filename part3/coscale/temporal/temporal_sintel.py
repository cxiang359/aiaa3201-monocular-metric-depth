"""CPU evaluation of held-out Sintel temporal jitter from sealed per-frame outputs."""
import argparse,csv,json,math,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score

METHODS=('dp2_hplus','coscale')
STEP=8
def valid(d):
    return np.isfinite(d)&(d>0)

def fit(x,y):
    if len(x)<100 or np.ptp(x)==0: raise ValueError('insufficient varied shared samples')
    a=np.column_stack((x,np.ones_like(x)))
    keep=np.arange(len(x))
    for _ in range(6):
        beta=np.linalg.lstsq(a[keep],y[keep],rcond=None)[0]
        residual=np.square(a@beta-y)
        keep=np.argsort(residual,kind='stable')[:int(.8*len(x))]
    return np.linalg.lstsq(a[keep],y[keep],rcond=None)[0]

def at(a,x,y):
    return a[np.rint(y).astype(np.intp),np.rint(x).astype(np.intp)]

def read_flow(p,shape):
    with p.open('rb') as f:
        magic=np.fromfile(f,'<f4',1)
        w,h=np.fromfile(f,'<i4',2)
        uv=np.fromfile(f,'<f4')
    if magic.size!=1 or magic[0]!=202021.25 or (h,w)!=shape or uv.size!=h*w*2:
        raise ValueError(f'invalid FLO {p}')
    return uv.reshape(h,w,2)

def frame_arrays(frame,refs,seal,root):
    r=refs[frame]
    z=score.load_truth(root/'staged_holdout'/r['truth'])
    dp=[]
    for m in METHODS:
        q=seal[frame,m]
        d=np.load(root/'sealed_holdout_20261208'/q['path'],allow_pickle=False)
        if d.shape!=z.shape or score.prediction_sha(d)!=q['sha256']:raise ValueError(f'bad prediction {frame} {m}')
        dp.append(d)
    return z,dp

def sample_fit(frames,refs,seal,root):
    rows=[]
    for frame in frames:
        z,p=frame_arrays(frame,refs,seal,root)
        q=(slice(STEP//2,None,STEP),slice(STEP//2,None,STEP))
        z,p=z[q],[x[q] for x in p]
        ok=(z>=.001)&(z<=1000.)&np.isfinite(z)&valid(p[0])&valid(p[1])
        rows.append(np.column_stack([1/z[ok],1/p[0][ok],1/p[1][ok]]))
    tab=np.concatenate(rows)
    return np.array([fit(tab[:,j],tab[:,0]) for j in (1,2)]),len(tab)

def errors(t,dp,beta,x,y):
    z=at(t,x,y)
    p=np.array([at(d,x,y) for d in dp])
    used=(z>=.001)&(z<=1000.)&np.isfinite(z)&valid(p).all(axis=0)
    out=np.full(p.shape,np.nan)
    invaligned=np.zeros(p.shape)
    invaligned[:,used]=beta[:,0,None]/p[:,used]+beta[:,1,None]
    used&=valid(invaligned).all(axis=0)
    out[:,used]=-np.log(invaligned[:,used])-np.log(z[used])
    return out,used

def examine(seq,frames,refs,seal,branch,root,smoke):
    beta,fit_samples=sample_fit(frames,refs,seal,root)
    use=frames
    if smoke:
        use=[e for e in frames if e.endswith(('/0014','/0015'))]
        if len(use)!=2:raise ValueError('smoke pair missing')
    t,dp=frame_arrays(use[0],refs,seal,root)
    h,w=t.shape
    yy,xx=np.mgrid[STEP//2:h:STEP,STEP//2:w:STEP]
    x=xx.ravel().astype(float);y=yy.ravel().astype(float)
    alive=np.ones(x.size,dtype=bool)
    total=np.zeros((2,x.size));count=np.zeros(x.size,dtype=int)
    breakdown=defaultdict(lambda:dict(point_pairs=0,frame_pairs=0,change_sum=np.zeros(2)))
    pair_rows=[]
    old,ok=errors(t,dp,beta,x,y); alive&=ok
    for a,b in zip(use,use[1:]):
        if int(b.split('/')[-1])!=int(a.split('/')[-1])+1:raise ValueError('noncontiguous clip')
        fid=a.split('/')[-1]; rel=f'{seq}/frame_{fid}'
        asset=root/'assets/holdout_flow/training'
        flow=read_flow(asset/'flow'/f'{rel}.flo',(h,w))
        masks=[]
        for k in ('invalid','occlusions'):
            with Image.open(asset/k/f'{rel}.png') as f:masks.append(np.asarray(f.convert('L'))!=0)
        if any(q.shape!=(h,w) for q in masks):raise ValueError('bad mask shape')
        alive&=~at(masks[0]|masks[1],x,y)
        uv=at(flow,x,y)
        nx=x+uv[:,0];ny=y+uv[:,1]
        alive &= np.isfinite(nx)&np.isfinite(ny)&(nx>=0)&(ny>=0)&(nx<=w-1)&(ny<=h-1)
        x=np.where(alive,nx,0.);y=np.where(alive,ny,0.)
        truth,dep=frame_arrays(b,refs,seal,root)
        new,ok=errors(truth,dep,beta,x,y);alive&=ok
        delta=np.abs(new[:,alive]-old[:,alive])
        q=branch[a]['branch']!=branch[b]['branch']
        stat=breakdown['switch' if q else 'no_switch']; stat['frame_pairs']+=1
        stat['point_pairs']+=int(alive.sum());stat['change_sum']+=delta.sum(axis=1)
        pair_rows.append(dict(first=a,second=b,switch=q,paired_points=int(alive.sum()),
                             mean_change=delta.mean(axis=1).tolist() if alive.any() else None))
        total[:,alive]+=delta;count[alive]+=1;old=new
    ok=count>0
    for v in breakdown.values():
        v['mean_abs_change_point_equal']=(v.pop('change_sum')/v['point_pairs']).tolist() if v['point_pairs'] else None
    return dict(sequence=seq,alignment_inverse_depth=beta.tolist(),fit_samples=fit_samples,
      track_count=int(ok.sum()),mean_jitter_track_equal=(total[:,ok]/count[ok]).mean(axis=1).tolist() if ok.any() else None,
      switch_breakdown=dict(breakdown),frame_pairs=pair_rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--smoke',action='store_true')
    p.add_argument('--selftest',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.selftest:
        t=np.linspace(.1,2,500);np.testing.assert_allclose(fit(t,.5*t+.02),[.5,.02],atol=1e-12)
        g=np.ones((4,4));d=np.stack((g,g))
        err,ok=errors(g,d,np.array([[1.,0.],[1.,0.]]),np.array([0.,2.]),np.array([1.,2.]))
        assert ok.all() and (err==0).all()
        print('PASS inverse-depth fit and shared valid residual');return
    root=a.root.resolve()
    def csv_(p):
        with p.open(newline='') as f:return list(csv.DictReader(f))
    refs={r['image_id']:r for r in csv_(root/'staged_holdout/truth.csv')}
    seal={(r['image_id'],r['method']):r for r in csv_(root/'sealed_holdout_20261208/sealed.csv')}
    branch={r['image_id']:r for r in csv_(root/'sealed_holdout_20261208/branches.csv')}
    seqs=sorted({r['sequence'] for r in refs.values()})
    if a.smoke:seqs=['cave_4']
    ans=[]
    for seq in seqs:
        frames=sorted(r['image_id'] for r in refs.values() if r['sequence']==seq)
        assert len(frames)==50
        ans.append(examine(seq,frames,refs,seal,branch,root,a.smoke))
    outputs=[q['mean_jitter_track_equal'] for q in ans if q['track_count']>0]
    result=dict(variant='Sintel nearest-neighbor GT-flow track diagnostic',methods=METHODS,
      grid_spacing_px=STEP,smoke_only=a.smoke,seqs=len(seqs),
      mean_jitter_sequence_equal=np.mean(outputs,axis=0).tolist() if outputs else None,clips=ans)
    if a.out:
        with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    else:print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
