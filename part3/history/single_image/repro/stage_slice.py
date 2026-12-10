from pathlib import Path
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import sys,json,zlib,time
kind=sys.argv[1]
spec=json.loads(Path('archive_offsets.json').read_text())[kind]
cache=Path('../selected',kind);cache.mkdir(parents=True,exist_ok=True)
target=Path('data',kind+'.zip')
marker=Path('logs',kind+'.ready')
def member(row):
    name,offset,n,crc,method,plain=row
    p=cache/name.replace('/','__')
    def verified(b):return len(b)==plain and zlib.crc32(b)==crc
    if p.exists() and verified(p.read_bytes()):return name,p
    parts=[]
    for lo in range(offset,offset+n,98304):
        hi=min(offset+n-1,lo+98303)
        part=p.with_name(p.name+f'.{lo}.part')
        if not part.exists() or part.stat().st_size!=hi-lo+1:
            for retry in range(6):
                try:
                    req=Request(spec['url'],headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'})
                    with urlopen(req,timeout=10) as r:
                        if r.status!=206 or r.headers.get('Content-Range')!=f"bytes {lo}-{hi}/{spec['size']}":raise ValueError(r.headers.get('Content-Range'))
                        b=r.read(hi-lo+2)
                    if len(b)!=hi-lo+1:raise IOError('short chunk')
                    part.write_bytes(b)
                    break
                except Exception:
                    if retry==5:raise
                    time.sleep((retry+1)/2)
        parts.append(part)
    b=b''.join(x.read_bytes() for x in parts)
    b=zlib.decompress(b,-15) if method==8 else b
    if not verified(b):raise ValueError(f'CRC or size mismatch for {name}')
    p.write_bytes(b)
    for f in parts:f.unlink(missing_ok=True)
    return name,p
if not marker.exists():
    tmp=Path('data',kind+'.selected.tmp')
    with ZipFile(tmp,'w') as z,ThreadPoolExecutor(6) as pool:
        for i,(name,p) in enumerate(pool.map(member,spec['items']),1):
            z.write(p,name)
            if i%5==0:print(kind,i,len(spec['items']),flush=True)
    if not marker.exists():tmp.replace(target);marker.touch()
    print('ready',kind,flush=True)
