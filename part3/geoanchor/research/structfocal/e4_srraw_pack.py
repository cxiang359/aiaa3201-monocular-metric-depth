"""E4 (part3/structfocal-plan.md section 18): pack SR-RAW test JPGs (real optical zoom 24-240 mm) as single-image clips.

GT focal in px = 35 mm-equivalent focal x image diagonal (px) / 43.27 mm, after resizing the long side to 1920.
Only the original JPGs (test/<seq>/0000k.JPG), never aligned/ (cropped).

    python part3/structfocal/e4_srraw_pack.py --src ~/p3_data/srraw/jpg --pack ~/p3_data/e0_pack
"""
import argparse
import glob
import json
import math
import os

from PIL import Image, ImageOps

LONG = 1920


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/p3_data/srraw/jpg"))
    ap.add_argument("--pack", default=os.path.expanduser("~/p3_data/e0_pack"))
    a = ap.parse_args()
    clips, skipped = [], 0
    for p in sorted(glob.glob(f"{a.src}/*/*.JPG")):
        seq, k = p.split("/")[-2], os.path.basename(p)[:-4]
        im = Image.open(p)
        f35 = im.getexif().get_ifd(0x8769).get(0xA405)  # FocalLengthIn35mmFilm
        if not f35:
            skipped += 1
            continue
        im = ImageOps.exif_transpose(im).convert("RGB")
        s = LONG / max(im.size)
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
        W, H = im.size
        rel = f"srraw/{seq}_{k}.png"
        im.save(f"{a.pack}/{rel}")
        f = float(f35) * math.hypot(W, H) / 43.27
        clips.append(dict(name=f"srraw_{seq}_{k}", dataset="srraw", seq=seq, focal_mm=int(f35),
                          frames=[dict(key=k, rgb=rel, K=[f, f, (W - 1) / 2, (H - 1) / 2])]))
    json.dump(clips, open(f"{a.pack}/manifest_e4.json", "w"), indent=1)
    print(len(clips), "images,", skipped, "skipped (no focal)")


if __name__ == "__main__":
    main()
