"""SR-RAW official *train* split as a Mode Z blind test (PREREG_stage2.md section 7). Runs on a machine that can
reach Google Drive (the server cannot): reads only the JPG members of zoom-train.zip over HTTP range requests,
applies E4's preprocessing exactly (structfocal/e4_srraw_pack.py in tag archive/GeoAnchor: EXIF transpose, long side 1920 LANCZOS, PNG,
GT focal = f35 x diagonal / 43.27; images without FocalLengthIn35mmFilm skipped) and writes a Mode Z manifest whose
paths point at the server copy.

    python part3/geoanchor/data/srraw_train.py --out ~/p3_data/srraw_train --server_root /data/disk1/scratch/jzhao469/srraw_train
"""
import argparse
import io
import threading
import json
import math
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

LONG = 1920
_TL = threading.local()


def fetch_member(job):
    try:
        return _fetch_member(job)
    except Exception as ex:  # noqa: BLE001  never stop the whole download for one member; it is retried next run
        return dict(seq=job[2][0].split("/")[-2], key=os.path.basename(job[2][0])[:-4], f35=None, error=str(ex))


def _fetch_member(job):
    url, size, info, out = job
    seq, k = info[0].split("/")[-2], os.path.basename(info[0])[:-4]
    dst = f"{out}/png/{seq}_{k}.png"
    meta = f"{out}/meta/{seq}_{k}.json"
    if os.path.exists(meta):
        return json.load(open(meta))
    if not hasattr(_TL, "z"):  # one remote zip handle (central directory read once) per thread
        sys.path.insert(0, out)
        from remote_zip import RangeFile
        _TL.z = zipfile.ZipFile(io.BufferedReader(RangeFile(url, size, block=8 << 20), buffer_size=8 << 20))
    data = _TL.z.read(info[0])
    im = Image.open(io.BytesIO(data))
    f35 = im.getexif().get_ifd(0x8769).get(0xA405)
    rec = dict(seq=seq, key=k, f35=int(f35) if f35 else None)
    if f35:
        im = ImageOps.exif_transpose(im).convert("RGB")
        s = LONG / max(im.size)
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
        im.save(dst)
        W, H = im.size
        rec.update(W=W, H=H, f=float(f35) * math.hypot(W, H) / 43.27)
    json.dump(rec, open(meta, "w"))
    return rec


def build_manifest(out, server_root, idx, recs):
    """Mode Z manifest from per-image records; only sequences whose every JPG has been processed."""
    done = {}
    for r in recs:
        done.setdefault(r["seq"], []).append(r)
    man, skipped = [], []
    for s in sorted(done):
        if len(done[s]) != len(idx[s]):
            continue
        rs = sorted((r for r in done[s] if r["f35"]), key=lambda r: r["key"])
        sizes = {(r["W"], r["H"]) for r in rs}
        if len(rs) < 2 or len(sizes) != 1:
            skipped.append((s, len(rs), sorted(sizes)))
            continue
        W, H = rs[0]["W"], rs[0]["H"]
        fr = [dict(key=r["key"], rgb=f"{server_root}/png/{s}_{r['key']}.png", full=[W, H], crop=[0, 0, W, H],
                   resize="none", post={}, zoom=r["f"] / rs[0]["f"], focal_mm=r["f35"],
                   K=[r["f"], r["f"], (W - 1) / 2, (H - 1) / 2]) for r in rs]
        man.append(dict(name=f"srraw_{s}", frames=fr, traj="optical", zooms=[f["zoom"] for f in fr], W=W, H=H,
                        mode="Z", split="srraw", group="OZ", source=f"srraw_{s}", dataset="srraw"))
    json.dump(man, open(f"{out}/z_srraw.json", "w"))
    return man, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/p3_data/srraw_train"))
    ap.add_argument("--server_root", default="/data/disk1/scratch/jzhao469/srraw_train")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--manifest_only", action="store_true", help="write the manifest of the sequences finished so far")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/png", exist_ok=True)
    os.makedirs(f"{a.out}/meta", exist_ok=True)
    sys.path.insert(0, a.out)
    from remote_zip import SIZE, URL
    idx = json.load(open(f"{a.out}/train_jpg_index.json"))
    if a.manifest_only:
        recs = [json.load(open(f"{a.out}/meta/{f}")) for f in os.listdir(f"{a.out}/meta")]
        man, skipped = build_manifest(a.out, a.server_root, idx, recs)
        print(f"partial manifest: {len(man)} complete sequences, skipped {skipped}")
        return
    jobs = [(URL, SIZE, info, a.out) for s in sorted(idx) for info in sorted(idx[s])]
    recs = []
    with ThreadPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(fetch_member, jobs)):
            recs.append(r)
            if n % 100 == 0:
                print(f"{n + 1}/{len(jobs)} {r['seq']}_{r['key']} f35={r['f35']}", flush=True)
    errs = [r for r in recs if r.get("error")]
    recs = [r for r in recs if not r.get("error")]
    man, skipped = build_manifest(a.out, a.server_root, idx, recs)
    print(f"FETCH_ERRORS {len(errs)}", flush=True)
    n_img = sum(len(c["frames"]) for c in man)
    print(f"{len(recs)} JPGs read, {sum(1 for r in recs if not r['f35'])} without f35; skipped sequences {skipped}; "
          f"{len(man)} sequences / {n_img} images in the manifest", flush=True)


if __name__ == "__main__":
    main()
