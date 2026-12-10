"""Single-image GPU runner. Give it only an opaque PNG directory, never scoring files."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

p=argparse.ArgumentParser()
p.add_argument('--model',choices=['hplus','moge'],required=True)
p.add_argument('--rgb',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--revision',required=True,help='Actual model code revision and weight SHA256(s); included in cache key')
p.add_argument('--moge-weights',type=Path)
p.add_argument('--previous-run-root',type=Path,help='Prior 261205 Linux run directory with hf_model/ and hf_weights/. Uses local H+ and focal checkpoints.')
p.add_argument('--limit',type=int)
p.add_argument('--resolution-level',type=int,default=9)
p.add_argument('--verify-focal-px',type=float,help='E1 debug only: run first image twice and compare ratio')
a=p.parse_args()
if a.verify_focal_px is not None and not (a.limit==1 and a.model=='hplus' and a.verify_focal_px>0):
    p.error('--verify-focal-px only allowed in a one-image H+ diagnostic')
import torch
if not torch.cuda.is_available(): raise SystemExit('No CUDA GPU visible')
paths=sorted(a.rgb.glob('*.png'))[:a.limit]
if not paths or any(not x.stem.isdecimal() for x in paths): raise SystemExit('Need opaque numbered PNG inputs')
a.out.mkdir(parents=True,exist_ok=True)
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
config=dict(model=a.model,revision=a.revision,torch=str(torch.__version__),cuda=torch.version.cuda,
            resolution_level=a.resolution_level,precision='bf16' if a.model=='hplus' else 'fp16',
            implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if a.model=='moge':
    if not a.moge_weights or not a.moge_weights.is_file(): p.error('provide staged MoGe-2 ViT-L weight file')
    config['moge_weight_sha256']=digest(a.moge_weights)
elif a.previous_run_root:
    root=a.previous_run_root
    hpath=root/'hf_model/model.safetensors'
    fpath=root/'hf_weights/focal.safetensors'
    config['hplus_sha256']=digest(hpath)
    config['focal_sha256']=digest(fpath)
    config['hplus_config_sha256']=digest(root/'hf_model/config.json')
    if config['hplus_sha256']!='cfc532336019abd2128b04be2c2967175522e46de69222ef72b87c6675ee3b17' or config['focal_sha256']!='8f567d1c97ff916137288668f6bd306ce2094da2e2b852b0e4539dbb139c8c86':
        raise SystemExit('Prior H+ or focal checkpoint differs from verified 261205 weights')
config_key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
t0=time.perf_counter()
if a.model=='hplus':
    if not torch.cuda.is_bf16_supported(): raise SystemExit('BF16 unavailable for pinned protocol')
    if a.previous_run_root:
        from depth_pro_2 import DepthPro2
        from depth_pro_2.model import to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator
        from safetensors.torch import load_file
        model=DepthPro2.from_pretrained(str(root/'hf_model'),precision=torch.bfloat16,strict=True,local_files_only=True)
        model.fov=FOVEstimator(torch.bfloat16)
        model.fov.load_state_dict(load_file(str(fpath)),strict=True)
        model=model.cuda().eval()
        def transform(image):
            return to_normalized_tensor(image,device=torch.device('cuda'))
    else:
        from depth_pro_2 import create_model_and_transforms
        model, transform=create_model_and_transforms('depthpro2-h',precision=torch.bfloat16)
else:
    from moge.model.v2 import MoGeModel
    model=MoGeModel.from_pretrained(a.moge_weights).to('cuda').eval()
if not next(model.parameters()).is_cuda: raise SystemExit('Unexpected CPU model')
torch.cuda.synchronize()
load_s=time.perf_counter()-t0
run=[]
with torch.inference_mode():
    for path in paths:
        target=a.out/(path.stem+'.npz')
        rgb_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if target.exists() and a.verify_focal_px is None:
            with np.load(target,allow_pickle=False) as cache:
                if str(cache['rgb_sha256'])==rgb_sha and str(cache['config_sha256'])==config_key:
                    run.append(dict(id=path.stem,cached=True))
                    continue
        with Image.open(path) as im: rgb=np.asarray(im.convert('RGB')).copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        if a.model=='hplus':
            inp=transform(rgb)
            ans=model.infer(inp,f_px=None)
            f=float(ans['focallength_px'])
        else:
            inp=torch.from_numpy(rgb).to('cuda').permute(2,0,1).float()/255.
            ans=model.infer(inp,resolution_level=a.resolution_level,fov_x=None,use_fp16=True)
            f=float(ans['intrinsics'][0,0])*rgb.shape[1]
        if not np.isfinite(f) or f<=0: raise RuntimeError(f'Invalid focal estimate {f}')
        depth=ans['depth'].float().cpu().numpy()
        valid=np.isfinite(depth)&(depth>0)
        if 'mask' in ans and ans['mask'] is not None: valid &= ans['mask'].cpu().numpy().astype(bool)
        if depth.shape!=rgb.shape[:2] or not valid.any(): raise RuntimeError('Bad depth or image coordinates')
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        run.append(dict(id=path.stem,focal_px=f,valid_fraction=float(valid.mean()),seconds=elapsed,
                        reserved_gib=torch.cuda.max_memory_reserved()/2**30))
        if a.verify_focal_px is not None:
            other=model.infer(inp,f_px=a.verify_focal_px)['depth'].float().cpu().numpy()
            ratio=depth*(a.verify_focal_px/f)
            m=np.isfinite(other)&np.isfinite(ratio)&(other>0)
            if not m.any() or not np.allclose(other[m],ratio[m],rtol=.005,atol=.005) or not np.array_equal(np.isposinf(other),np.isposinf(ratio)):
                raise RuntimeError('Official focal override and algebraic conversion differ')
            run[-1]['focal_override_check']='pass'
        else:
            tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as out:
                np.savez_compressed(out,depth=depth,mask=valid,focal_px=f,rgb_sha256=rgb_sha,config_sha256=config_key)
            tmp.replace(target)
report=dict(config=config,gpu=torch.cuda.get_device_name(),load_s=load_s,images=run)
(a.out/('focal_diagnostic.json' if a.verify_focal_px is not None else 'run.json')).write_text(json.dumps(report,indent=2)+'\n')
