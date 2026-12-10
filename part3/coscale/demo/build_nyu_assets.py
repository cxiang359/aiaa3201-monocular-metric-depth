"""Generate only report composites from verified Round 4 NYU assets on the authorized disk."""
import argparse,csv,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def region(metric,keep,size=76):
    def sums(a):
        s=np.pad(a,((1,0),(1,0))).cumsum(0,dtype='float64').cumsum(1)
        return s[size:,size:]-s[:-size,size:]-s[size:,:-size]+s[:-size,:-size]
    n=sums(keep)
    k=np.where(n>=size**2*.9,sums(np.where(keep,metric,0))/np.maximum(n,1),-np.inf)
    y,x=np.unravel_index(k.argmax(),k.shape)
    assert np.isfinite(k[y,x])
    return int(x),int(y),size

def main():
    a=argparse.ArgumentParser()
    a.add_argument('round4',type=Path); a.add_argument('out',type=Path)
    arg=a.parse_args(); r=arg.round4.resolve(); o=arg.out.resolve()
    o.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),o/'build_nyu_assets.py') if '__file__' in globals() and Path(__file__).is_file() else None
    sys.path.insert(0,str(r))
    import score
    ds=r/'staged_nyu'; se=r/'sealed_completion_20261208_nyu'
    cfg=sha(r/'frozen_config.json')
    ids={'001136':('best',1),'001401':('median',327),'000089':('worst',654)}
    im={q['image_id']:q for q in rows(ds/'rgb_manifest.csv') if q['image_id'] in ids}
    gt={q['image_id']:q for q in rows(ds/'truth.csv') if q['image_id'] in ids}
    ss={(q['image_id'],q['method']):q for q in rows(se/'sealed.csv') if q['image_id'] in ids}
    ms={(q['image_id'],q['method']):q for q in rows(r/'scored_completion_20261208_nyu/per_image.csv') if q['image_id'] in ids}
    au={q['image_id']:q for q in rows(se/'branches.csv') if q['image_id'] in ids}
    keep_roi=np.zeros((480,640),bool); keep_roi[45:471,41:601]=True
    dep=plt.get_cmap('viridis').with_extremes(bad='#30343c')
    err=plt.get_cmap('magma').with_extremes(bad='#30343c')
    norms=[Normalize(0,10),Normalize(0,2)]
    cases=[]; demo=None
    for i,(grp,rank) in ids.items():
        rgbpath=ds/im[i]['rgb']; ref=im[i]['rgb_sha256']; assert sha(rgbpath)==ref
        rgb=np.asarray(Image.open(rgbpath).convert('RGB'))
        g=score.load_truth(ds/gt[i]['truth']); assert g.shape==rgb.shape[:2]==(480,640)
        arrays={}; metric={}; digests={}
        for m in ('dp2_hplus','coscale_s','coscale'):
            row=ss[i,m]; z=np.load(se/row['path'],allow_pickle=False)
            digest=score.prediction_sha(z)
            assert digest==row['sha256']
            _,_,pixels,vals=next(score.score(g,z,'nyu')); old=ms[i,m]
            assert pixels==int(old['pixels']) and all(abs(float(old[k])-v)<1e-12 for k,v in vals.items())
            arrays[m]=z; metric[m]=vals; digests[m]=digest
        h,e=arrays['dp2_hplus'],arrays['coscale']
        valid=np.isfinite(g)&(g>=.001)&(g<=10)
        def positive(z):return np.isfinite(z)&(z>0)
        def masked(z,ok):return np.ma.array(z,mask=~ok)
        ch=np.clip(h,.001,10); ce=np.clip(e,.001,10)
        eh=abs(ch-g); ee=abs(ce-g)
        aok=valid&keep_roi&positive(h)&positive(e)
        delta=eh-ee
        rx,ry,w=region(delta if grp=='best' else -delta if grp=='worst' else np.minimum(eh,ee),aok)
        sl=np.s_[ry:ry+w,rx:rx+w]
        local_h=float(np.mean(eh[sl][aok[sl]])); local_e=float(np.mean(ee[sl][aok[sl]]))
        fig,ax=plt.subplots(2,4,figsize=(13.4,6.4))
        titles=('RGB (box marks the region)','RGB detail','NYU filled reference','Original H+','CoScale-S','Frozen CoScale','H+ absolute error','CoScale absolute error')
        aa=ax.flat
        for v,title in zip(aa,titles): v.set_title(title,fontsize=10); v.axis('off')
        aa[0].imshow(rgb); aa[0].add_patch(Rectangle((rx,ry),w,w,fill=False,color='gold',linewidth=2))
        aa[1].imshow(rgb[sl]); aa[2].imshow(masked(g,valid),cmap=dep,norm=norms[0])
        for j,m in zip((3,4,5),('dp2_hplus','coscale_s','coscale')):
            z=arrays[m]; aa[j].imshow(masked(z,positive(z)),cmap=dep,norm=norms[0],interpolation='nearest')
        for j,z in zip((6,7),(eh,ee)):
            aa[j].imshow(masked(z,aok),cmap=err,norm=norms[1],interpolation='nearest')
            aa[j].add_patch(Rectangle((rx,ry),w,w,fill=False,color='gold',linewidth=1))
        fig.subplots_adjust(left=.035,right=.985,top=.85,bottom=.17,wspace=.08,hspace=.22)
        for j,(cm,norm,label) in enumerate(zip((dep,err),norms,('Depth (m; values over 10 saturated)','Absolute error (m; values over 2 saturated)'))):
            cax=fig.add_axes([.10+j*.46,.095,.34,.019]); c=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cm),cax=cax,orientation='horizontal'); c.set_label(label,fontsize=9)
        def line(m):
            z=metric[m];return f"{z['absrel']:.4f} / {z['delta1']:.2%} / {z['rmse']:.3f} m"
        b=au[i]; gain=metric['dp2_hplus']['absrel']-metric['coscale']['absrel']
        fig.suptitle(f"NYU #{i} | {grp} | {b['branch']} x{float(b['scale']):.4f} | AbsRel gain {gain:+.4f}",fontsize=15,y=.97)
        fig.text(.5,.91,f"AbsRel / delta1 / RMSE: H+ {line('dp2_hplus')}   |   CoScale {line('coscale')}",ha='center',fontsize=10)
        fig.text(.5,.028,f"Dark gray: invalid or outside common scored support. RGB/depth show full image; errors use NYU crop. Box mean error: {local_h:.2f} to {local_e:.2f} m.",ha='center',fontsize=8)
        fig.savefig(o/f'nyu_{i}_{grp}.png',dpi=200); plt.close(fig)
        cases.append(dict(sample=i,group=grp,rank=rank,gain=gain,branch=b['branch'],scale=float(b['scale']),region_xywh=[rx,ry,w,w],local_error_h=local_h,local_error_e12d=local_e,metrics=metric,arrays=digests,rgb_sha256=ref,pixels=pixels))
        if grp=='best': demo=(i,rgb,h,e)
    i,rgb,h,e=demo
    # Choose a fixed illustrative threshold from the original prediction only, then lock it for both.
    finite=np.isfinite(h)&(h>0)
    focus=round(float(np.quantile(h[finite],.40))*4)/4
    transition=.5; radius=10.
    base=Image.fromarray(rgb)
    blurred=np.asarray(base.filter(ImageFilter.GaussianBlur(radius)),dtype=float)
    def apply(z):
        ok=np.isfinite(z)&(z>0)
        t=np.clip((np.where(ok,z,focus)-focus)/transition,0,1)
        alpha=t*t*(3-2*t)
        return alpha,np.rint(rgb*(1-alpha[:,:,None])+blurred*alpha[:,:,None]).astype('uint8')
    ah,oh=apply(h); ae,oe=apply(e)
    fig,ax=plt.subplots(2,3,figsize=(11.5,6.4))
    for v,title,data in zip(ax.flat,('RGB','H+ blur weight','CoScale blur weight','Shared blurred source','H+ result','CoScale result'),(rgb,ah,ae,blurred.astype('uint8'),oh,oe)):
        v.imshow(data,cmap='gray',vmin=0,vmax=1) if data.ndim==2 else v.imshow(data)
        v.set_title(title); v.axis('off')
    fig.subplots_adjust(top=.89,bottom=.08,left=.03,right=.97,wspace=.08,hspace=.16)
    fig.suptitle(f'NYU #{i} | distance-based background blur',fontsize=15)
    fig.text(.5,.035,f'Blur starts beyond {focus:.2f} m; transition {transition:.2f} m; Gaussian radius {radius:.0f} px. Invalid does not blur. No reference depth used.',ha='center',fontsize=9)
    fig.savefig(o/'application_blur.png',dpi=180);plt.close(fig)
    import subprocess
    from PIL import ImageDraw,ImageFont
    ff=r/'round4_video_deps/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
    font=ImageFont.truetype('DejaVuSans.ttf',20)
    canvas=Image.new('RGB',(1008,318),'#171b24')
    draw=ImageDraw.Draw(canvas)
    for j,(label,arr) in enumerate(zip(('Original RGB','Original H+ blur','Frozen coscale blur'),(rgb,oh,oe))):
        frame=Image.fromarray(arr).resize((320,240),Image.Resampling.LANCZOS)
        x=12+j*332
        canvas.paste(frame,(x,38))
        draw.text((x,9),label,font=font,fill='white')
    draw.text((12,288),f'NYU #{i} | threshold {focus:.2f} m | transition {transition:.2f} m | radius {radius:.0f} px',font=font,fill='white')
    raw=canvas.tobytes()
    movie=o/'application_blur.mp4'
    with subprocess.Popen([str(ff),'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1008x318','-r','24','-i','pipe:0','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE) as proc:
        for _ in range(72): proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError('application video encoding failed')
    shutil.copyfile(r/'rollercoaster_completion_20261208/rgb_hplus_coscale_24fps.mp4',o/'rollercoaster_rgb_hplus_coscale_24fps.mp4')
    rv=json.loads((r/'rollercoaster_completion_20261208/summary.json').read_text())
    assert sha(o/'rollercoaster_rgb_hplus_coscale_24fps.mp4')==rv['video_sha256']
    meta={'cases':cases,'blur':dict(sample=i,threshold_m=focus,transition_m=transition,gaussian_radius_px=radius,changed_over_0_05=int((abs(ae-ah)>.05).sum()),h_strong_pixels=int((ah>=.9).sum()),e_strong_pixels=int((ae>=.9).sum()),pixels=rgb.shape[0]*rgb.shape[1]),'rollercoaster':rv,'config_file_sha256':cfg}
    (o/'verification.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta))
if __name__=='__main__': main()
