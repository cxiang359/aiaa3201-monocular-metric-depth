import sys,os,numpy as np
sys.path.insert(0,os.path.expanduser('~/aiaa3201-monocular-metric-depth/part3/focal_gap'))
from gap_data import bonn
rng=np.random.default_rng(0)
def ransac(P,kmax=4,iters=400,minfrac=0.05):
    out=[];idx=np.arange(len(P));N0=len(P)
    for _ in range(kmax):
        if len(idx)<500:break
        best=None
        for _ in range(iters):
            s=rng.choice(idx,3,replace=False);n=np.cross(P[s[1]]-P[s[0]],P[s[2]]-P[s[0]]);nn=np.linalg.norm(n)
            if nn<1e-9:continue
            n/=nn;inl=np.abs((P[idx]-P[s[0]])@n)<0.01*np.maximum(P[idx,2],1)
            if best is None or inl.sum()>best.sum():best=inl
        if best.sum()<minfrac*N0:break
        out.append(idx[best]);idx=idx[~best]
    return out
fgt=542.8
for name in ['balloon2','crowd2','person_tracking2']:
    c=bonn(os.path.expanduser('~/p3_data/bonn'),name,n=110)
    H,W=c['depth'].shape[1:];cx,cy=(W-1)/2,(H-1)/2
    v,u=np.mgrid[0:H:3,0:W:3]
    sets=[]
    for t in range(0,110,10):
        z=c['depth'][t][::3,::3];ok=(z>0.3)&(z<5)
        Z=z[ok];uu=u[ok]-cx;vv=v[ok]-cy
        P=np.stack([uu*Z/fgt,vv*Z/fgt,Z],-1)
        sets.append((Z,uu,vv,ransac(P)))
    res=[]
    for b in np.linspace(-0.06,0.06,25):  # offset in inverse depth (1/m)
        fs=[]
        for Z,uu,vv,pl in sets:
            Zp=1/(1/Z+b)
            Q=np.stack([uu*Zp,vv*Zp,Zp],-1)
            ms=[np.linalg.lstsq(Q[s],np.ones(len(s)),rcond=None)[0] for s in pl]
            for i in range(len(ms)):
                for j in range(i+1,len(ms)):
                    mi,mj=ms[i],ms[j]
                    ni=np.array([mi[0],mi[1],mi[2]/fgt]);nj=np.array([mj[0],mj[1],mj[2]/fgt])
                    a=np.degrees(np.arccos(abs(ni@nj)/np.linalg.norm(ni)/np.linalg.norm(nj)))
                    r=-mi[2]*mj[2]/(mi[0]*mj[0]+mi[1]*mj[1])
                    if a>70 and r>0: fs.append(np.sqrt(r))
        res.append((b,np.median(fs),len(fs)))
    for b,f,n in res:
        if abs(b*100)%2<1e-6 or abs(f-fgt)<25: print(f'{name} disp offset {b:+.3f} 1/m  (depth at 3m -> {1/(1/3+b):.2f} m)  median f={f:.0f} n={n}')
