"""Integration test with synthetic cached depth only. No GPU or downloaded images."""
import csv,json,struct,subprocess,sys,tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
repro=here.parent/'repro'
sys.path.insert(0,str(repro))
import fusion
sys.path.insert(0,str(here))
from run_round2 import BASELINES, MODELS, make, qual_scores, sha, write, read

with tempfile.TemporaryDirectory() as td:
    t=Path(td);cache=t/'cache';rgb=t/'rgb';rgb.mkdir()
    image=np.full((8,8),70,'uint8')
    gt=np.full((8,8),12,dtype='<f4')
    mask=np.ones(gt.shape,bool)
    for model in MODELS:
        (cache/model).mkdir(parents=True)
        (cache/model/'run.json').write_text(json.dumps({'config':{'model':model}}))
    maps=[];previous=[]
    for i in range(124):
        file=f'{i:04}.png';p=rgb/file
        Image.fromarray(image).convert('RGB').save(p);s=sha(p.read_bytes())
        fam=f'scene{i%7}';key=f'{fam}/{i:04}'
        row=dict(opaque=file,image_id=key,family=fam,sequence=fam+'_'+str(i%2),group='dev',depth='z.dpt',camera='x.cam')
        maps.append(row)
        collections=[]
        for j,model in enumerate(MODELS):
            z=np.full(gt.shape,11.+j)
            if j==0:z[0,0]=np.inf
            valid=np.isfinite(z)
            c=sha(json.dumps({'model':model},sort_keys=True).encode())
            np.savez(cache/model/(p.stem+'.npz'),depth=z,mask=valid,focal_px=600+j*30,rgb_sha256=s,config_sha256=c)
            collections.append((z,valid,600+j*30,{}))
        if i==0:
            methods={m:qual_scores(a,gt,mask,1000.)[0] for _,m,a,_,_ in make(collections,fusion) if m in BASELINES}
        previous += [dict(image_id=key,method=k,**v) for k,v in methods.items()]
    write(t/'map.csv',maps);write(t/'prev.csv',previous)
    args=[sys.executable,str(here/'run_round2.py')]
    shared=['--map',str(t/'map.csv'),'--cache',str(cache),'--rgb',str(rgb),'--repro',str(repro),'--require-no-gpu']
    # The prediction command runs before a truth archive even exists.
    subprocess.run(args+['predict-hashes','--out',str(t/'pred')]+shared,check=True)
    hashes=t/'pred/prediction_hashes.csv'
    with ZipFile(t/'truth.zip','w') as z:
        z.writestr('z.dpt',struct.pack('<fii',202021.25,8,8)+gt.tobytes())
        z.writestr('x.cam',struct.pack('<f',202021.25)+np.r_[np.eye(3).ravel(),np.zeros(12)].astype('<f8').tobytes())
    subprocess.run(args+['score','--out',str(t/'scored'),'--depth',str(t/'truth.zip'),
                         '--verify-predictions',str(hashes),'--previous-per-image',str(t/'prev.csv')]+shared,check=True)
    folds=json.loads((t/'scored/folds.json').read_text())
    assert len(folds)==7 and sum(len(f['validation_images']) for f in folds)==124
    assert all(set(f['train_images']).isdisjoint(f['validation_images']) for f in folds)
    assert (t/'scored/prediction_hashes.csv').read_bytes()==hashes.read_bytes()
    assert len(read(t/'scored/baseline_checks.csv'))==124*len(BASELINES)
    assert {r['method'] for r in read(t/'scored/per_image.csv')}>={'E6_select','E7_direct','E8_finite','E9_local','E10_full'}
    print('PASS synthetic 372-cache pipeline, score reproduction, seven folds and prediction hashes before truth exists')
