import sys,os,numpy as np
sys.path.insert(0,os.path.expanduser('~/aiaa3201-monocular-metric-depth/part3/focal_gap'))
from gap_data import bonn
rng=np.random.default_rng(0)
def ransac_planes(Q,P,kmax=5,thr=0.02,iters=400,minfrac=0.04):
    # Q: q-space points (N,3); P: metric points at GT f for thresholds. returns q-space normals + fractions
    out=[]; idx=np.arange(len(P)); N0=len(P)
    for _ in range(kmax):
        if len(idx)<500: break
        best=None
        for _ in range(iters):
            s=rng.choice(idx,3,replace=False)
            n=np.cross(P[s[1]]-P[s[0]],P[s[2]]-P[s[0]]); nn=np.linalg.norm(n)
            if nn<1e-9: continue
            n/=nn; d=-n@P[s[0]]
            r=np.abs(P[idx]@n+d); inl=r<thr*np.maximum(P[idx,2],1)/2
            if best is None or inl.sum()>best[1].sum(): best=(n,inl)
        if best[1].sum()<minfrac*N0: break
        sel=idx[best[1]]
        # LS refit in q-space (plane in q is plane in P): m.q = 1 form
        A=Q[sel]; m=np.linalg.lstsq(A,np.ones(len(A)),rcond=None)[0]
        out.append((m,len(sel)/N0))
        idx=idx[~best[1]]
    return out
def unit(m,f):
    n=np.array([m[0],m[1],m[2]/f]); return n/np.linalg.norm(n)
for name in ['balloon2','crowd2','person_tracking2']:
    c=bonn(os.path.expanduser('~/p3_data/bonn'),name,n=110)
    H,W=c['depth'].shape[1:]; cx,cy=(W-1)/2,(H-1)/2; fgt=c['K'][0,0]
    v,u=np.mgrid[0:H:3,0:W:3]
    angs=[];fs=[]
    for t in range(0,110,10):
        z=c['depth'][t][::3,::3]; ok=(z>0.3)&(z<5)
        Q=np.stack([(u-cx)*z,(v-cy)*z,z],-1)[ok]; P=Q.copy(); P[:,:2]/=fgt
        pl=ransac_planes(Q,P)
        for i in range(len(pl)):
            for j in range(i+1,len(pl)):
                ni,nj=unit(pl[i][0],fgt),unit(pl[j][0],fgt)
                a=np.degrees(np.arccos(abs(ni@nj)))
                if a>60:
                    mi,mj=pl[i][0],pl[j][0]; r=-mi[2]*mj[2]/(mi[0]*mj[0]+mi[1]*mj[1])
                    f=np.sqrt(r) if r>0 else np.nan
                    ai=np.degrees(np.arccos(abs(ni[2]))); aj=np.degrees(np.arccos(abs(nj[2])))
                    angs.append(a); fs.append(f)
                    print(f'{name} t={t:3d} planes {i}{j} frac {pl[i][1]:.2f}/{pl[j][1]:.2f} alpha {ai:.0f}/{aj:.0f} angle@GT {a:.1f}  f={f:.0f}')
    print(name,'angle median %.1f'%np.median(angs),' f median %.0f'%np.nanmedian(fs))
