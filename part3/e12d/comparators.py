"""Emit and seal predeclared comparisons from three pinned caches, without labels."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import e12d,repair

NAMES=('E0_H+','E0_MoGe','E0_Student_PointMap','E5_adaptive','E6_select',
       'E12e','E12d','X_student_primary','E12c_fixed')
def predictions(vals,cfg):
    (h,hq,_),(m,mq,_),(s,sq,_)=vals
    h,m,s=(x.astype('float64') for x in (h,m,s))
    hv,mv,sv=(e12d.valid(x,q) for x,q in ((h,hq),(m,mq),(s,sq)))
    z,_,b,diag=e12d.fuse(*vals,cfg)
    bv=e12d.valid(b,hv)
    use_s=diag['branch']=='student'
    fill_s=np.where(~sv&hv,h,s)
    p=repair.Profile()
    aux,both,fin,_=repair.condition(b,bv,s,sv,m,mv,p,False)
    fixed=b.copy(); fixed[~bv&both]=aux[~bv&both]
    fixed[fin]=np.exp((1-p.mix)*np.log(b[fin])+p.mix*np.log(aux[fin]))
    return dict(zip(NAMES,(h,m,s,b,s if use_s else b,fill_s if use_s else b,z,fill_s,fill_s if use_s else fixed))),diag

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True,help='CSV: image_id,rgb,hplus,moge,student; no labels')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with a.inputs.open(newline='') as f:
        rd=csv.DictReader(f)
        if set(rd.fieldnames or ())!={'image_id','rgb',*e12d.MODELS}: p.error('unexpected input columns')
        rows=list(rd)
    if not rows or len({r['image_id'] for r in rows})!=len(rows): p.error('need unique image IDs')
    lock=json.loads(Path(__file__).with_name('frozen_config.json').read_text())
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'sealed.csv').open('x',newline='') as f,(a.out/'branches.csv').open('x',newline='') as d:
        w=csv.writer(f);w.writerow(('image_id','method','path','sha256'))
        dd=None
        for i,row in enumerate(rows):
            # Identifier is exclusively an output key, not an input into fusion.
            where=a.inputs.parent
            vals=e12d.cache_inputs(where/row['rgb'],[where/row[k] for k in e12d.MODELS],lock)
            out,audit=predictions(vals,lock['fusion'])
            audit={'image_id':row['image_id'],**audit}
            if dd is None:
                dd=csv.DictWriter(d,fieldnames=audit.keys());dd.writeheader()
            dd.writerow(audit)
            for j,(m,z) in enumerate(out.items()):
                path=f'{i:06d}_{j:02d}.npy'
                np.save(a.out/path,z,allow_pickle=False)
                w.writerow((row['image_id'],m,path,hashlib.sha256(np.asarray(z,dtype='<f8',order='C').tobytes()).hexdigest()))
if __name__=='__main__': main()
