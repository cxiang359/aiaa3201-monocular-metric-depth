import csv, hashlib, json, math, statistics, sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
stage = root / 'staged_nyu'
manifest = stage / 'rgb_manifest.csv'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
with manifest.open(newline='') as f:
    rows = list(csv.DictReader(f))
ordered = sorted((stage / 'rgb').glob('*.png'))
digests = [sha(p) for p in ordered]
assert len(rows) == len(ordered) == 654
assert len({r['image_id'] for r in rows}) == 654
by_name = {Path(r['rgb']).name: r for r in rows}
assert all(by_name[p.name]['rgb_sha256'] == d and by_name[p.name]['image_id'] == p.stem
           for p, d in zip(ordered, digests))
group = hashlib.sha256(('\n'.join(digests) + '\n').encode()).hexdigest()
lock_path = root / 'frozen_config.json'
lock = json.loads(lock_path.read_text())
runner_sha = sha(root / 'run_gpu.py')
batch = root / 'gpu_completion_20261208_nyu'
assert {p.stem for p in batch.glob('*.npz')} == {p.stem for p in ordered}
if len(sys.argv) > 2:
    copy = Path(sys.argv[2])
    copy.mkdir(parents=True, exist_ok=False)
    (copy / 'rgb_manifest.csv').write_bytes(manifest.read_bytes())
    (copy / 'frozen_config.json').write_bytes(lock_path.read_bytes())
print(json.dumps(dict(group=group, manifest_sha256=sha(manifest), frozen_sha256=sha(lock_path),
                      runner_sha256=runner_sha, manifest_order_matches=[r['image_id'] for r in rows] == [p.stem for p in ordered])))
def valid(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0
def percentile(values, fraction):
    xs = sorted(values)
    index = (len(xs) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return xs[lo] + (xs[hi] - xs[lo]) * (index - lo)
for model in ('hplus', 'moge', 'student'):
    meta = lock['models'][model]
    assert meta['config']['implementation'] == runner_sha
    path = batch / 'cache' / group / model / runner_sha[:8] / meta['config_sha256'] / 'run.json'
    data = json.loads(path.read_bytes())
    assert data['config'] == meta['config']
    if len(sys.argv) > 2:
        (copy / (model + '.run.json')).write_bytes(path.read_bytes())
        assert sha(copy / (model + '.run.json')) == sha(path)
    ids = [f'{i:06d}' for i in range(len(ordered))]
    expected = set(ids)
    counts = Counter(row['id'] for row in data['images'])
    unique = [r for r in data['images'] if r['id'] in expected and counts[r['id']] == 1]
    cached = [r for r in unique if r.get('cached') is True]
    new = [r for r in unique if r.get('cached') is not True]
    good = [r for r in new if valid(r.get('seconds')) and valid(r.get('reserved_gib'))]
    seconds = [r['seconds'] for r in good]
    result = dict(model=model, path=str(path.relative_to(root)), sha256=sha(path), gpu=data['gpu'],
              config=data['config'], log_rows=len(data['images']), present=len(expected & counts.keys()),
              cached=len(cached), new=len(new), missing=len(expected - counts.keys()),
              duplicate=sum(v-1 for v in counts.values()), unexpected=len(counts.keys()-expected),
              invalid_timing_or_memory=len(new)-len(good), valid=len(good),
              ordered=[r['id'] for r in data['images']] == ids, load_s=data['load_s'])
    if seconds:
        result.update(median_s=statistics.median(seconds), mean_s=statistics.fmean(seconds),
                      p90_s=percentile(seconds,.9), peak_reserved_gib=max(r['reserved_gib'] for r in good))
    print(json.dumps(result))
