from pathlib import Path
import json, re, hashlib, csv, sys, math
from collections import defaultdict
from statistics import median
if len(sys.argv)!=2:
    raise SystemExit('Usage: summarize_model_runtime.py FORMAL_DIR')
d=Path(sys.argv[1])
g=defaultdict(list)
batches=sorted((d/'ledger').glob('*/completed.json'))
assert len(batches)==87, len(batches)
for p in batches:
    j=json.loads(p.read_text())
    ds=j['dataset']
    n=p.parent.name
    assert n==f"{ds}_b{j['batch']}"
    batchdirs=[q for q in d.glob(n+'*') if q.name==n or re.fullmatch(n+r'_retry_\d+',q.name)]
    files=[f for q in batchdirs for f in q.glob('cache/*/*/*/*/run.json')]
    assert len(files)==3,(n,len(files))
    for f in files:
        m=f.parts[-4]
        assert m in ['hplus','moge','student']
        o=json.loads(f.read_text())
        items=o['images']
        assert len(items)==j['images'] and len({i['id'] for i in items})==j['images'], n
        for i in items:
            assert 0<=i['seconds']<float('inf') and 0<i['reserved_gib']<float('inf')
        assert 0<=o['load_s']<float('inf')
        g[ds,m].append((n,o['load_s'],items,hashlib.sha256(f.read_bytes()).hexdigest(),f.parts[-2]))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['dataset','model','batches','images','forward_s','load_s','forward_plus_load_s','median_frame_s','max_reserved_gib','run_records_sha256','config_sha256'])
for (ds,m),q in sorted(g.items()):
    t=[i['seconds'] for _,_,items,_,_ in q for i in items]
    assert len(t)=={'diode':771,'kitti':1000,'eth3d':454}[ds]
    assert len({n for n,*_ in q})==len(q)
    config={i[4] for i in q}
    assert len(config)==1
    sha=hashlib.sha256(''.join(f'{n},{h}\n' for n,_,_,h,_ in sorted(q)).encode()).hexdigest()
    l=math.fsum(i[1] for i in q)
    w.writerow([ds,m,len(q),len(t),f'{math.fsum(t):.6f}',f'{l:.6f}',f'{math.fsum(t)+l:.6f}',f'{median(t):.6f}',max(i['reserved_gib'] for _,_,items,_,_ in q for i in items),sha,config.pop()])
