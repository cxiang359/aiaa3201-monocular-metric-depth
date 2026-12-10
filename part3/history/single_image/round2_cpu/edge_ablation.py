"""Exploratory boundary-protected local repair, separate from the E6–E10 main table."""
import argparse,sys,time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from repair import valid,condition,log_safe,mean5
from run_round2 import PROFILES,MODELS,locked_config,pixels,table,read,write,dump,fingerprint,qual_scores,choose,summarize,same

def predict(h,m,s,hv,mv,sv,profile):
    hv,mv,sv=valid(h,hv),valid(m,mv),valid(s,sv)
    aux,both,finite,_=condition(h,hv,s,sv,m,mv,profile,False)
    # Use auxiliary geometry to detect large four-neighbor jumps, then veto only
    # edits of finite estimates in that neighborhood. Do not veto hole fills.
    l=log_safe(aux,both)
    edge=np.zeros(l.shape,bool)
    a=(np.abs(np.diff(l,axis=0))>.25)&both[1:]&both[:-1]
    b=(np.abs(np.diff(l,axis=1))>.25)&both[:,1:]&both[:,:-1]
    edge[1:]|=a;edge[:-1]|=a;edge[:,1:]|=b;edge[:,:-1]|=b
    protect=mean5(edge)>0
    finite &= ~protect
    out=h.copy(); holes=~hv&both
    out[holes]=aux[holes]
    out[finite]=np.exp((1-profile.mix)*np.log(h[finite])+profile.mix*np.log(aux[finite]))
    return out,protect

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('map','cache','rgb','out','repro'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--depth',type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.repro.resolve()))
    from pilot_cpu import load_truth
    manifest=table(args.map);expected={m:locked_config(args.cache,m) for m in MODELS}
    folds=[];res=[];hashes=[];start=time.monotonic();prefix=args.out/'hashes.csv'
    comparison={(r['opaque'],r['profile']):r['sha256'] for r in read(prefix)} if args.depth else {}
    if not args.depth and prefix.exists():raise FileExistsError(prefix)
    z=None
    try:
        for row in manifest:
            key=row['opaque']
            aa=pixels(key,args.cache,args.rgb,expected)
            (h,hv,_,_),(m,mv,_,_),(s,sv,_,_)=aa
            for name,prof in PROFILES.items():
                out,protect=predict(h,m,s,hv,mv,sv,prof)
                code=fingerprint(out)
                if not args.depth:
                    hashes.append(dict(opaque=key,profile=name,sha256=code))
                    continue
                if code!=comparison[(key,name)]:raise AssertionError(key)
                if z is None:z=ZipFile(args.depth)
                z0,_,mask=load_truth(z,row)
                stat,_=qual_scores(out,z0,mask,1000.)
                res.append(dict(**{k:row[k] for k in ('image_id','family','sequence','group')},
                      method='X_edge_local',profile=name,**stat,changed_fraction=float((~same(out,h)).mean()),
                      raw_invalid_fraction=float((~valid(out)).mean()),note='',protected_fraction=float(protect.mean())))
    finally:
        if z:z.close()
    if args.depth:
        merged,folds,search=choose(res,manifest)
        summary,families=summarize(merged)
        write(args.out/'per_image.csv',merged);write(args.out/'summary.csv',summary)
        write(args.out/'per_family.csv',families);write(args.out/'training_search.csv',search)
        dump(args.out/'folds.json',folds)
    else:write(prefix,hashes)
    dump(args.out/('score_info.json' if args.depth else 'prediction_info.json'),dict(images=len(manifest),time_s=time.monotonic()-start))
if __name__=='__main__':main()
