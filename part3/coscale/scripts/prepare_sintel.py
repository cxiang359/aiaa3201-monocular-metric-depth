"""Stage official Sintel RGB and truth for the frozen split (frozen/sintel_split.json)."""
import argparse,csv,hashlib,io,json
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from contextlib import ExitStack

def csvout(path,fields,rows):
    with path.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scope',choices=('holdout','full'),required=True)
    p.add_argument('--rgb',type=Path,required=True,help='official image archive or member root')
    p.add_argument('--depth',type=Path,required=True,help='official depth archive or member root')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--predictions',type=Path,help='existing scripts/infer.py output; write the seal_variants input CSV only')
    a=p.parse_args()
    here=Path(__file__).resolve().parents[1]/'frozen'
    spec=json.loads((here/'sintel_split.json').read_text())
    cases=[]
    for seq,e in sorted(spec.items()):
        if a.scope=='holdout' and e['group']!='holdout': continue
        for frame in e['frames']:
            cases.append((seq,int(frame),e['family']))
    if len(cases)!=(300 if a.scope=='holdout' else 1064): raise ValueError('unexpected frozen split')
    out=a.out.resolve()
    if a.predictions:
        lock=json.loads((here/'frozen_config.json').read_text())
        cache=[]
        names=sorted((out/'rgb').glob('*.png'))
        if len(names)!=len(cases): raise ValueError('RGB staging incomplete')
        group=hashlib.sha256(('\n'.join(hashlib.sha256(n.read_bytes()).hexdigest() for n in names)+'\n').encode()).hexdigest()
        for i,((seq,frame,_),f) in enumerate(zip(cases,names,strict=True)):
            if f.stem!=f'{i:06d}': raise ValueError('RGB manifest order changed')
            files=[]
            for m,v in lock['models'].items():
                q=a.predictions.resolve()/'cache'/group/m/v['config']['implementation'][:8]/v['config_sha256']/f'{i:06d}.npz'
                if not q.is_file(): raise ValueError(f'missing prediction {q}')
                files.append(q)
            cache.append((f'{seq}/{frame:04d}',f,*files))
        csvout(out/'comparators_inputs.csv',('image_id','rgb',*lock['models'].keys()),cache)
        return
    if (out/'truth.csv').exists(): raise FileExistsError(out/'truth.csv')
    (out/'rgb').mkdir(parents=True,exist_ok=True);(out/'truth').mkdir(exist_ok=True)
    with ExitStack() as stack:
        read=lambda path: (stack.enter_context(ZipFile(path)).read if path.is_file() else lambda n: (path/n).read_bytes())
        rgb,depth=read(a.rgb),read(a.depth)
        ir=[];tr=[]
        for i,(seq,frame,fam) in enumerate(cases):
            tag=f'{seq}/frame_{frame:04d}'; image_id=f'{seq}/{frame:04d}'
            rp=f'rgb/{i:06d}.png';tp=f'truth/{i:06d}.dpt'
            # Re-encode through RGB/Pillow like the archived development loader; no EXIF.
            with Image.open(io.BytesIO(rgb('training/final/'+tag+'.png'))) as im:
                im.convert('RGB').save(out/rp)
            (out/tp).write_bytes(depth('training/depth/'+tag+'.dpt'))
            ir.append((image_id,rp,hashlib.sha256((out/rp).read_bytes()).hexdigest()))
            tr.append((image_id,seq,fam,'sintel',tp))
    csvout(out/'rgb_manifest.csv',('image_id','rgb','rgb_sha256'),ir)
    csvout(out/'truth.csv',('image_id','sequence','family','dataset','truth'),tr)
if __name__=='__main__': main()
