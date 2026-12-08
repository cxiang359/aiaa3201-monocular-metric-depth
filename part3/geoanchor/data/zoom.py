"""Digital zoom: centre crop, optionally resized back to the original size, and the matching intrinsics.

Manifest frame fields used here: `base` [W, H] (optional: the original frame is first resized to this size with
INTER_AREA, i.e. a lower-resolution camera; K was scaled accordingly by make_manifest), `crop` [x0, y0, w, h] (absent = no crop), `resize` (absent / "none" = keep the crop's
size; else the cv2 interpolation name used to scale it back to `full` [W, H]), `post` {jpeg_q, sharpen}.
The principal point is assumed at the image centre (as in StructFocal), so only centre crops are generated.
"""
import cv2
import numpy as np

INTERP = dict(area=cv2.INTER_AREA, bilinear=cv2.INTER_LINEAR, bicubic=cv2.INTER_CUBIC)


def center_crop_box(W, H, z):
    w, h = int(round(W / z)), int(round(H / z))
    return [(W - w) // 2, (H - h) // 2, w, h]


def transform_K(K, box, resize, full):
    fx, fy, cx, cy = K
    x0, y0, w, h = box
    fx, fy, cx, cy = fx, fy, cx - x0, cy - y0
    if resize and resize != "none":
        sx, sy = full[0] / w, full[1] / h
        fx, fy, cx, cy = fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
    return [fx, fy, cx, cy]


def apply(img, fr):
    """img: the original RGB uint8 frame; fr: a manifest frame dict. Returns the frame Depth Pro 2 sees."""
    if "base" in fr and tuple(img.shape[1::-1]) != tuple(fr["base"]):
        img = cv2.resize(img, tuple(fr["base"]), interpolation=cv2.INTER_AREA)
    if "crop" in fr:
        x0, y0, w, h = fr["crop"]
        img = img[y0:y0 + h, x0:x0 + w]
        r = fr.get("resize", "none")
        if r != "none":
            img = cv2.resize(img, tuple(fr["full"]), interpolation=INTERP[r])
    post = fr.get("post") or {}
    if post.get("gain"):  # Mode Z augmentation: exposure
        img = np.clip(img.astype(np.float32) * post["gain"], 0, 255).astype(np.uint8)
    if post.get("blur", 0) > 0:  # Mode Z augmentation: mild blur, independent of the zoom factor
        img = cv2.GaussianBlur(img, (0, 0), post["blur"])
    if post.get("sharpen", 0) > 0:
        b = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1 + post["sharpen"], b, -post["sharpen"], 0)
    if post.get("jpeg_q"):
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(post["jpeg_q"])])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(img)


def sample_zoom(rng, lo=1.0, hi=3.0):
    """log-uniform zoom factor in [lo, hi]."""
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def scale_K(K, sx, sy):
    """Intrinsics after resizing the whole frame by (sx, sy) (pixel-centre convention)."""
    fx, fy, cx, cy = K
    return [fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5]
