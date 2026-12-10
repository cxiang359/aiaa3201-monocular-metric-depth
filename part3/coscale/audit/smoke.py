"""Audit (original evaluation disk): one-image CPU smoke test of seal_variants.py and score.py
against the archived development hashes and scores."""
import csv,hashlib,subprocess,tempfile,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the coscale package importable
from coscale.variants import FROM_LEGACY
canon = lambda m: FROM_LEGACY.get(m, m)  # archived files use the legacy method keys (E12d, E0_H+, ...)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from coscale import pipeline as cs
import score

base=Path(sys.argv[1]).resolve()
here=Path(__file__).resolve().parents[1]/'scripts'
with tempfile.TemporaryDirectory() as t:
    t=Path(t)
    with (base/'expanded/screen_map.csv').open() as f: row=next(csv.DictReader(f))
    name=row['opaque']; rgb=base/'expanded/screen_rgb'/name
    with (t/'inputs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('image_id','rgb',*cs.MODELS))
        w.writerow(('smoke',rgb,*[base/'cache'/m/(Path(name).stem+'.npz') for m in cs.MODELS]))
    with ZipFile(base/'expanded/data/depth.zip') as z:
        (t/'truth.dpt').write_bytes(z.read(row['depth']))
    (t/'truth.csv').write_text('image_id,sequence,family,dataset,truth\nsmoke,seq,fam,sintel,truth.dpt\n')
    run=lambda module,*args:subprocess.run([sys.executable,str(here/module),*map(str,args)],check=True)
    run('seal_variants.py','--inputs',t/'inputs.csv','--out',t/'sealed')
    with (t/'sealed/sealed.csv').open() as f: sealed={canon(r['method']):r['sha256'] for r in csv.DictReader(f)}
    with (base/'round3-exec/full/prediction_hashes.csv').open() as f:
        old={canon(r['method']):r['prediction_sha256'] for r in csv.DictReader(f) if r['opaque']==name}
    assert len(sealed)==9 and all(old[m]==h for m,h in sealed.items())
    run('score.py','--manifest',t/'truth.csv','--predictions',t/'sealed/sealed.csv','--out',t/'scored')
    with (t/'scored/per_image.csv').open() as f: pred={canon(x['method']):x for x in csv.DictReader(f) if x['protocol']=='main'}
    with (base/'round3-exec/full/per_image.csv').open() as f:
        old={canon(x['method']):x for x in csv.DictReader(f) if x['opaque']==name}
    assert len(pred)==9 and all(abs(float(x[k])-float(old[m][k]))<1e-10 for m,x in pred.items() for k in score.METRICS)
    z=np.ones((480,640));d=z.copy();d[:45,:]=99.;d[:,:41]=99.
    assert list(score.score(z,d,'nyu'))[0][3]==dict(absrel=0,delta1=1,rmse=0)
    z=np.ones((1,2));d=np.array([[1.25,1.]])
    assert next(score.score(z,d,'sintel'))[3]['delta1']==.5
    print('PASS nine sealed comparator hashes and scores, NYU crop, strict delta1')
