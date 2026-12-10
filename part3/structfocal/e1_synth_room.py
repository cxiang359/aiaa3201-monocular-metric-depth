import sys,os,numpy as np
sys.path.insert(0,os.path.expanduser('~/aiaa3201-monocular-metric-depth/part3/structfocal'))
from structfocal import frame_votes, aggregate, weighted_median
rng=np.random.default_rng(1)
H,W,f=480,640,542.8; cx,cy=(W-1)/2,(H-1)/2
v,u=np.mgrid[0:H,0:W].astype(float)
rays=np.stack([(u-cx)/f,(v-cy)/f,np.ones_like(u)],-1)
# room: x in [-2,2], y (down) floor at y=1.2, ceiling y=-1.5, z walls at 4 (front), x walls at +-2.5; plus a box
planes=[(np.array([0,1,0.]),1.2),(np.array([0,1,0.]),-1.5),(np.array([0,0,1.]),4.5),(np.array([1,0,0.]),2.5),(np.array([1,0,0.]),-2.5),(np.array([0,0,1.]),-3)]
def render(R,t,noise):
    d=rays@R.T  # world ray dirs
    best=np.full((H,W),np.inf)
    for n,c in planes:
        den=d@n; s=(c-n@t)/np.where(np.abs(den)<1e-9,1e-9,den)
        best=np.where((s>0.1)&(s<best),s,best)
    Z=best  # ray z-component in camera =1, so s is depth
    return Z*(1+noise*rng.standard_normal(Z.shape))
def rot(pitch,yaw):
    cp,sp,cyw,syw=np.cos(pitch),np.sin(pitch),np.cos(yaw),np.sin(yaw)
    Rx=np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]);Ry=np.array([[cyw,0,syw],[0,1,0],[-syw,0,cyw]])
    return Ry@Rx
for noise in [0.0,0.01,0.03]:
  for f0 in [460,640]:
    V=[];pf=[]
    for k in range(40):
        R=rot(np.radians(rng.uniform(-35,5)),np.radians(rng.uniform(-40,40)))
        Z=render(R,np.array([rng.uniform(-1,1),0,rng.uniform(-1,1)]),noise)
        vv=frame_votes(Z,(Z>0.3)&(Z<8),f0,cx,cy); V+=vv
        if vv: pf.append(weighted_median(np.array([x['f'] for x in vv]),np.array([x['w'] for x in vv])))
    fs,info=aggregate(V,f0)
    pf=np.array(pf)
    print(f'noise {noise:.2f} f0 {f0}: video f={fs:.1f} ({100*(fs/f-1):+.1f}%)  votes {info["n_votes"]}  single-frame median|err| {100*np.median(np.abs(pf/f-1)):.1f}%')
