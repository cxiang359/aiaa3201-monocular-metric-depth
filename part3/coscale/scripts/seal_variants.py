"""Compute and seal the nine compared methods from three cached predictions, without labels.

Writes <out>/sealed.csv (image_id, method, path, sha256), one .npy per prediction,
and <out>/branches.csv with the CoScale diagnostics. Scoring reads only sealed arrays.
"""
import argparse,csv,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the coscale package importable
from coscale import pipeline as cs
from coscale.variants import METHODS, predictions

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True,help='CSV: image_id,rgb,hplus,moge,student; no labels')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with a.inputs.open(newline='') as f:
        rd=csv.DictReader(f)
        if set(rd.fieldnames or ())!={'image_id','rgb',*cs.MODELS}: p.error('unexpected input columns')
        rows=list(rd)
    if not rows or len({r['image_id'] for r in rows})!=len(rows): p.error('need unique image IDs')
    lock=cs.load_lock()
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'sealed.csv').open('x',newline='') as f,(a.out/'branches.csv').open('x',newline='') as d:
        w=csv.writer(f);w.writerow(('image_id','method','path','sha256'))
        dd=None
        for i,row in enumerate(rows):
            # Identifier is exclusively an output key, not an input into fusion.
            where=a.inputs.parent
            vals=cs.cache_inputs(where/row['rgb'],[where/row[k] for k in cs.MODELS],lock)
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
