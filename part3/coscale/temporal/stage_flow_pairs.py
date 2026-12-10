# Archive helper: needs the staging modules `assets` and `stage_holdout` from the original
# evaluation disk (not part of this repository). Kept for provenance of frame_pairs.csv.
"""Fetch just official flow, invalid and occlusion members for cached holdout clips."""
from concurrent.futures import ThreadPoolExecutor
import argparse,json,struct,time,zlib
from pathlib import Path
from zipfile import ZipFile
from assets import SOURCES
from stage_holdout import RemoteZip
p=argparse.ArgumentParser()
p.add_argument('--smoke',action='store_true')
a=p.parse_args()
here=Path(__file__).resolve().parent
rows=json.loads((here/'sintel_split.json').read_text())
scope={k:[14] if a.smoke else v['frames'][:-1] for k,v in rows.items()
       if (k=='cave_4' if a.smoke else v['group']=='holdout')}
remote=RemoteZip(SOURCES['sintel_flow.zip'])
with ZipFile(remote) as z:
    files={}
    for seq, frames in scope.items():
        for f in frames:
            for key,ext in [('flow','flo'),('invalid','png'),('occlusions','png')]:
                n=f'training/{key}/{seq}/frame_{f:04d}.{ext}'
                files[n]=z.getinfo(n)
out=here/'assets'/'holdout_flow'
def one(item):
    name,obj=item
    dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True)
    verify=lambda b: len(b)==obj.file_size and zlib.crc32(b)==obj.CRC
    if dest.is_file() and verify(dest.read_bytes()):return
    for attempt in range(4):
        try:
            h=remote.range(obj.header_offset,obj.header_offset+30)
            if h[:4]!=b'PK\x03\x04':raise ValueError('invalid member header')
            n,ex=struct.unpack_from('<HH',h,26);lo=obj.header_offset+30+n+ex
            b=remote.range(lo,lo+obj.compress_size)
            b=zlib.decompress(b,-15) if obj.compress_type==8 else b
            if not verify(b):raise ValueError(f'invalid member CRC for {name}')
            t=dest.with_suffix(dest.suffix+'.part');t.write_bytes(b);t.replace(dest);return
        except (ValueError,OSError):
            if attempt==3:raise
            time.sleep(1+attempt)
with ThreadPoolExecutor(max_workers=4) as pool:
    for i,_ in enumerate(pool.map(one,files.items()),1):
        if i%25==0:print(i,'/',len(files),flush=True)
(out/('smoke.ready' if a.smoke else 'holdout_flow.ready')).write_text(f'{len(files)} CRC-checked official ZIP members\n')
print('ready',len(files),flush=True)
