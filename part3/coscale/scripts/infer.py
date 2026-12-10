"""Run CoScale end to end on one RGB image or a folder of PNG images.

The three frozen models run one after another on the GPU (frozen/run_gpu.py),
their predictions are cached by RGB hash and configuration hash, and CoScale fuses them.
Output: one <stem>.npz per image with depth (m), mask and diagnostics.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the coscale package importable
from coscale import pipeline as cs
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rgb',type=Path,help='one RGB image or folder of uniquely named RGB images')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--base',required=True,type=Path,help='staged 261207 model root')
    p.add_argument('--apple',required=True,type=Path,help='staged Apple H+ root')
    p.add_argument('--cache-root',type=Path,help='shared cache keyed by model, config and RGB SHA-256')
    a=p.parse_args()
    lock=cs.load_lock()
    base=a.base.resolve(); apple=a.apple.resolve(); out=a.out.resolve()
    runner=cs.FROZEN/'run_gpu.py'  # byte-identical frozen runner; its hash is part of the config
    expected=lock['models']
    if not all(cs.file_sha(runner)==e['config']['implementation'] for e in expected.values()):
        raise ValueError('runner version differs from frozen release')
    paths=[a.rgb] if a.rgb.is_file() else sorted(x for x in a.rgb.iterdir() if x.suffix.lower()=='.png')
    if not paths or len({x.stem for x in paths})!=len(paths):
        p.error('supply an image or nonempty unique-stem PNG directory')
    # The old runner consumes numbered PNGs. Preserve byte-identical PNGs for archive reuse;
    # for a non-PNG single image use a lossless RGB PNG conversion, without EXIF.
    out.mkdir(parents=True,exist_ok=True)
    shared=(a.cache_root or (out/'by_rgb_hash')).resolve()
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with tempfile.TemporaryDirectory(prefix='coscale-input-') as tmp:
        stage=Path(tmp)
        for i,src in enumerate(paths):
            dest=stage/f'{i:06d}.png'
            if src.suffix.lower()=='.png': shutil.copyfile(src,dest)
            else:
                from PIL import Image
                with Image.open(src) as im: im.convert('RGB').save(dest)
        names=[cs.file_sha(stage/f'{i:06d}.png') for i in range(len(paths))]
        group=hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()
        for model in cs.MODELS:
            meta=expected[model]['config']
            target=out/'cache'/group/model/meta['implementation'][:8]/expected[model]['config_sha256']
            pool=shared/model/expected[model]['config_sha256']; pool.mkdir(parents=True,exist_ok=True)
            target.mkdir(parents=True,exist_ok=True)
            for i,ident in enumerate(names):
                lab=target/f'{i:06d}.npz'; saved=pool/(ident+'.npz')
                if saved.is_file() and not lab.exists():
                    try: os.link(saved,lab)
                    except OSError: shutil.copyfile(saved,lab)
            extra=[]
            deps=base/'vendor/python'
            local_env=env.copy()
            if model=='hplus':
                extra=['--previous-run-root',str(apple)]
                local_env['PYTHONPATH']=str(deps)
            else:
                weight=base/'weights'/('student_pointmap.pt' if model=='student' else 'moge-2-vitl.pt')
                if cs.file_sha(weight)!=meta['moge_weight_sha256']: raise ValueError(f'weight hash mismatch: {model}')
                source=base/'vendor/src'
                utils=source/'utils3d-3fab839f0be9931dac7c8488eb0e1600c236e183'
                roots=(source/'metric-anything-616a5e6762f5fc40d1a4ef990fee04c800532f59'/'models/student_pointmap'
                       if model=='student' else next(source.glob('MoGe-*'),source/'moge'))
                if not (roots/'moge/model/v2.py').is_file() or not utils.is_dir():
                    raise ValueError(f'missing pinned source: {roots}')
                local_env['PYTHONPATH']=os.pathsep.join(map(str,(roots,utils,base/'vendor/python_alt',deps)))
                extra=['--moge-weights',str(weight)]
            subprocess.run([sys.executable,str(runner),'--model',meta['model'],'--rgb',str(stage),
                            '--out',str(target),'--revision',meta['revision'],'--resolution-level',
                            str(meta['resolution_level']),*extra],env=local_env,check=True)
            real=json.loads((target/'run.json').read_text())['config']
            if real!=meta: raise ValueError(f'runtime differs from lock: {model}')
            for i,ident in enumerate(names):
                lab=target/f'{i:06d}.npz'; saved=pool/(ident+'.npz')
                if not saved.exists():
                    try: os.link(lab,saved)
                    except FileExistsError: pass
                    except OSError:
                        with tempfile.NamedTemporaryFile(dir=pool,delete=False) as t:
                            with lab.open('rb') as f: shutil.copyfileobj(f,t)
                        os.replace(t.name,saved)
        for i,src in enumerate(paths):
            cache=[out/'cache'/group/m/expected[m]['config']['implementation'][:8]/
                   expected[m]['config_sha256']/f'{i:06d}.npz' for m in cs.MODELS]
            vals=cs.cache_inputs(stage/f'{i:06d}.png',cache,lock)
            z,q,_,diag=cs.fuse(*vals,lock['fusion'])
            with (out/(src.stem+'.npz')).open('xb') as f:
                np.savez_compressed(f,depth=z,mask=q,diagnostics_json=json.dumps(diag,sort_keys=True))
if __name__=='__main__': main()
