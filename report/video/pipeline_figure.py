"""Paper-style project pipeline figure, drawn with native PowerPoint shapes (editable).

    python report/video/pipeline_figure.py            # -> report/video/01_approach/pipeline_figure.pptx

The same drawing function is used by build_pptx.py for slide 2 (panels A-D, scaled).
Layout (figure units = inches on a 13.333 x 7.5 canvas):

    (A) Data -> (B) Baselines & reproduction -> (C) Evaluation -> (D) Findings      [three rows:
         stereo (GT) / single-image metric (GT) / video (no GT)]
    (E) Part 3, improvement A: flow correspondences -> joint scale-field solve -> fusion
    (F) also explored (B, C)      (G) application

Every number in the figure is copied from the repository's result files (see report/video/README.md).
"""
import os
import re
from io import BytesIO
from subprocess import run

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V = os.path.join(ROOT, "report", "video")
ASSET = os.path.join(V, "pptx_assets")
RAW = os.path.join(ROOT, "results", "raw")
FONT = "Times New Roman"

# category colours (fill, border) -- shared with the legend
C_DATA = ("F2F2F2", "7F7F7F")
C_MODEL = ("DBE1EB", "174DAF")      # classical algorithm / frozen pretrained model
C_OURS = ("FBE5D6", "C68451")       # our post-processing
C_EVAL = ("F0EAE0", "876325")       # evaluation
C_FIND = ("FDE9E7", "A01010")       # finding
NAVY, GOLD, ORANGE, RED, GRAY, GREEN = "174DAF", "876325", "C68451", "A01010", "595959", "2E7D32"
PANEL_BG = {"A": "F7F7F7", "B": "F3F6FB", "C": "FAF7F2", "D": "FDF5F4", "E": "FEF8F3", "F": "FAFAFA", "G": "F3F6FB"}


# ============================================================================ thumbnails
def _branch_img(path):
    data = run(["git", "-C", ROOT, "show", f"origin/part1a-2a:{path}"], capture_output=True, check=True).stdout
    return Image.open(BytesIO(data)).convert("RGB")


def _colorize(v01):
    import matplotlib.pyplot as plt
    lut = (plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return lut[np.clip(v01 * 255, 0, 255).astype(np.uint8)]


def make_thumbs():
    import json
    os.makedirs(ASSET, exist_ok=True)
    P = lambda n: os.path.join(ASSET, f"pipe_{n}.png")  # noqa: E731
    teddy = Image.open(os.path.join(V, "02_baseline/1a_stereo/teddy_comparison.png")).convert("RGB")
    teddy.crop((25, 65, 538, 492)).save(P("teddy_l"))
    teddy.crop((587, 65, 1100, 492)).save(P("teddy_r"))
    teddy.crop((1712, 65, 2225, 492)).save(P("teddy_disp"))
    teddy.crop((25, 608, 538, 1035)).save(P("teddy_depth"))
    nyu = _branch_img("part2/metric_depth/results/nyu_test_vits/figures/nyu_0001.png")
    nyu.crop((72, 233, 371, 456)).save(P("nyu_rgb"))
    nyu.crop((5, 600, 592, 1040)).save(P("nyu_pred"))
    demo = _branch_img("part3/metric_scale_calibration/results/nyu_global_scale_v1/demo/nyu_0001_demo.png")
    demo.crop((460, 445, 898, 775)).save(P("blur"))

    norm = json.load(open(os.path.join(ROOT, "results/figures/part1b_2b_davis/norm_params.json")))
    frames = np.load(os.path.join(RAW, "davis_frames/frames.npz"))["frames"]
    da2 = np.load(os.path.join(RAW, "part1b_da2/depth.npz"))["depth"]
    vda = np.load(os.path.join(RAW, "part2b_vda/depth.npz"))["depth"]
    a3 = np.load(os.path.join(RAW, "p3_a_A3/depth.npz"))["depth"]
    nda, nvda = norm["DA V2-S (frame-wise)"][1], norm["VDA-S (video)"][1]
    for t in (20, 43, 44, 66):
        Image.fromarray(frames[t]).save(P(f"rgb{t}"))
        Image.fromarray(_colorize(np.clip(da2[t] / nda, 0, 1))).save(P(f"da{t}"))
        Image.fromarray(_colorize(np.clip(vda[t] / nvda, 0, 1))).save(P(f"vda{t}"))
        Image.fromarray(_colorize(np.clip(a3[t] / nda, 0, 1))).save(P(f"a3{t}"))
    # 6x10 grid drawn over a DA V2 frame (schematic of the scale field's support, no fitted values)
    g = Image.open(P("da43")).convert("RGB")
    d = ImageDraw.Draw(g)
    W, H = g.size
    for i in range(1, 10):
        d.line([(W * i / 10, 0), (W * i / 10, H)], fill=(120, 200, 255), width=2)
    for j in range(1, 6):
        d.line([(0, H * j / 6), (W, H * j / 6)], fill=(120, 200, 255), width=2)
    g.save(P("grid"))
    return P


# ============================================================================ drawing helpers
class Canvas:
    """Maps figure inches to slide inches: X = ox + k * x."""

    def __init__(self, slide, ox=0.0, oy=0.0, k=1.0, fk=None):
        self.s, self.ox, self.oy, self.k = slide, ox, oy, k
        self.fk = fk if fk is not None else k  # font scale

    def _xywh(self, x, y, w, h):
        return (Inches(self.ox + self.k * x), Inches(self.oy + self.k * y), Inches(self.k * w), Inches(self.k * h))

    # -- text with _{sub} / ^{sup} markup and (text, fmt) runs
    def _runs(self, p, text, fmt):
        for part in re.split(r"(_\{[^}]*\}|\^\{[^}]*\})", text):
            if not part:
                continue
            base = None
            if part.startswith("_{"):
                part, base = part[2:-1], "-25000"
            elif part.startswith("^{"):
                part, base = part[2:-1], "30000"
            r = p.add_run()
            r.text = part
            f = r.font
            font = fmt.get("font", FONT)
            f.name = font
            rpr = r._r.get_or_add_rPr()
            for tg in ("a:latin", "a:ea", "a:cs", "a:sym"):
                el = rpr.find(qn(tg))
                if el is None:
                    el = etree.SubElement(rpr, qn(tg))
                el.set("typeface", font)
            f.size = Pt(fmt.get("size", 10) * self.fk)
            f.bold = fmt.get("bold", False)
            f.italic = fmt.get("italic", False)
            f.color.rgb = RGBColor.from_string(fmt.get("color", "000000"))
            if base:
                rpr.set("baseline", base)

    def text_into(self, tf, paras, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.04, spacing=1.0):
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(margin * self.k)
        tf.margin_top = tf.margin_bottom = Inches(0.02 * self.k)
        for i, para in enumerate(paras):
            if isinstance(para, (str, tuple)):
                para = [para]
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = spacing
            for run_ in para:
                text, fmt = (run_, {}) if isinstance(run_, str) else run_
                self._runs(p, text, fmt)

    def box(self, x, y, w, h, paras=None, fill=None, line=None, lw=1.0, dash=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            radius=0.12, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.04, spacing=1.0):
        sh = self.s.shapes.add_shape(shape, *self._xywh(x, y, w, h))
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = RGBColor.from_string(line)
            sh.line.width = Pt(lw * max(self.k, 0.6))
            if dash:
                sh.line.dash_style = 4
        else:
            sh.line.fill.background()
        etree.SubElement(sh._element.spPr, qn("a:effectLst"))
        if paras is not None:
            self.text_into(sh.text_frame, paras, align, anchor, margin, spacing)
        return sh

    def cat(self, x, y, w, h, paras, cat, **kw):
        return self.box(x, y, w, h, paras, fill=cat[0], line=cat[1], **kw)

    def text(self, x, y, w, h, paras, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.02, spacing=1.0):
        tb = self.s.shapes.add_textbox(*self._xywh(x, y, w, h))
        self.text_into(tb.text_frame, paras, align, anchor, margin, spacing)
        return tb

    def pic(self, path, x, y, w=None, h=None, border="BFBFBF"):
        iw, ih = Image.open(path).size
        if w and h:
            s = min(w / iw, h / ih)
            ww, hh = iw * s, ih * s
            x, y, w, h = x + (w - ww) / 2, y + (h - hh) / 2, ww, hh
        elif w:
            h = w * ih / iw
        else:
            w = h * iw / ih
        p = self.s.shapes.add_picture(path, *self._xywh(x, y, w, h))
        if border:
            p.line.color.rgb = RGBColor.from_string(border)
            p.line.width = Pt(0.5)
        return p

    def stack(self, paths, x, y, w, h, dx=0.07, dy=-0.06):
        """Offset stack of frames (front = last path), top-left of the back frame at (x, y)."""
        out = []
        n = len(paths)
        for i, pth in enumerate(paths):
            out.append(self.pic(pth, x + i * dx, y - (n - 1 - i) * dy * -1 + 0, w=w, h=h, border="FFFFFF"))
        return out

    def arrow(self, x0, y0, x1, y1, color="595959", lw=1.5, elbow=False):
        kind = MSO_CONNECTOR.ELBOW if elbow else MSO_CONNECTOR.STRAIGHT
        c = self.s.shapes.add_connector(kind, Inches(self.ox + self.k * x0), Inches(self.oy + self.k * y0),
                                        Inches(self.ox + self.k * x1), Inches(self.oy + self.k * y1))
        c.line.color.rgb = RGBColor.from_string(color)
        c.line.width = Pt(lw * max(self.k, 0.6))
        etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"), type="triangle", w="med", len="med")
        return c

    def panel(self, key, x, y, w, h, title, sub=None):
        bg = self.box(x, y, w, h, None, fill=PANEL_BG[key], line="A6A6A6", lw=1.0, dash=True, radius=0.03)
        t = self.text(x + 0.08, y + 0.04, w - 0.16, 0.3,
                      [[(f"({key}) ", {"size": 12.5, "bold": True, "color": NAVY}), (title, {"size": 12.5, "bold": True})]
                       + ([("   " + sub, {"size": 9.5, "italic": True, "color": GRAY})] if sub else [])])
        return [bg, t]

    def tag(self, x, y, text, cat=C_MODEL, w=0.52):
        return self.box(x, y, w, 0.17, [[(text, {"size": 7, "bold": True, "color": cat[1]})]], fill="FFFFFF", line=cat[1],
                        lw=0.6, radius=0.4, margin=0.01)


# ============================================================================ the figure
def draw(slide, P, ox=0.0, oy=0.0, k=1.0, fk=None, parts="ABCDEFGL"):
    """Draw the pipeline. Returns {panel key: [shapes]} for animation."""
    c = Canvas(slide, ox, oy, k, fk)
    S = {key: [] for key in "ABCDEFGL"}
    T = lambda key, *shapes: S[key].extend(shapes)  # noqa: E731
    ROW1, ROW2, ROW3 = 1.02, 2.07, 3.12   # row tops (stereo / metric / video)

    if "A" in parts:
        T("A", *c.panel("A", 0.15, 0.62, 2.3, 3.88, "Data"))
        T("A", c.pic(P("teddy_l"), 0.3, ROW1 + 0.02, w=0.85), c.pic(P("teddy_r"), 1.25, ROW1 + 0.02, w=0.85))
        T("A", c.text(0.22, ROW1 + 0.75, 2.2, 0.25, [[("Middlebury v3", {"size": 9.5, "bold": True}),
                                                      (" · 15 pairs + GT disparity", {"size": 9})]]))
        T("A", c.pic(P("nyu_rgb"), 0.27, ROW2 + 0.05, w=1.0))
        T("A", c.text(1.33, ROW2 + 0.05, 1.1, 0.8, [[("NYU Depth V2", {"size": 9.5, "bold": True})],
                                                     [("795 train / 654 test", {"size": 9})], [("metric GT (m)", {"size": 9})]]))
        T("A", *c.stack([P("rgb20"), P("rgb43"), P("rgb66")], 0.27, ROW3 + 0.14, 1.0, 0.56, dx=0.08, dy=-0.07))
        T("A", c.text(1.5, ROW3 + 0.1, 0.95, 0.9, [[("DAVIS", {"size": 9.5, "bold": True})],
                                                   [("rollercoaster", {"size": 9.5, "bold": True})],
                                                   [("70 frames", {"size": 9})], [("no depth GT", {"size": 9, "color": RED})]]))

    if "B" in parts:
        T("B", *c.panel("B", 2.6, 0.62, 4.45, 3.88, "Baselines & Reproduction"))
        # row 1: stereo
        m1 = c.cat(3.02, ROW1 + 0.12, 1.08, 0.62, [[("StereoSGBM", {"size": 10, "bold": True})], [("classical, CPU", {"size": 8.5})]], C_MODEL)
        a = c.arrow(4.12, ROW1 + 0.43, 4.3, ROW1 + 0.43)
        d1 = c.pic(P("teddy_disp"), 4.32, ROW1 + 0.05, w=0.95)
        a2 = c.arrow(5.29, ROW1 + 0.43, 5.62, ROW1 + 0.43)
        z1 = c.pic(P("teddy_depth"), 5.64, ROW1 + 0.05, w=0.95)
        f1 = c.text(4.25, ROW1 + 0.86, 2.4, 0.25, [[("disparity  →  ", {"size": 8.5, "color": GRAY}),
                                                     ("Z = fB / (d + d_{offs})", {"size": 9.5, "italic": True}),
                                                     ("  →  meters", {"size": 8.5, "color": GRAY})]], align=PP_ALIGN.CENTER)
        T("B", m1, a, d1, a2, z1, f1)
        # row 2: metric
        m2 = c.cat(3.02, ROW2 + 0.12, 1.08, 0.62, [[("UniDepthV2-S", {"size": 10, "bold": True})], [("ViT-S, RGB only", {"size": 8.5})]], C_MODEL)
        t2 = c.tag(3.6, ROW2 + 0.03, "❄ frozen")
        a = c.arrow(4.12, ROW2 + 0.43, 4.3, ROW2 + 0.43)
        z2 = c.pic(P("nyu_pred"), 4.32, ROW2 + 0.08, w=0.95)
        x2 = c.text(5.35, ROW2 + 0.06, 1.65, 0.85, [[("metric depth (m)", {"size": 9, "bold": True})],
                                                    [("no GT intrinsics", {"size": 8.5})], [("no test-time scaling", {"size": 8.5})],
                                                    [("CPU FP32 + H100 FP16", {"size": 8.5, "color": GRAY})]])
        T("B", m2, t2, a, z2, x2)
        # row 3: video
        m3 = c.cat(3.02, ROW3 + 0.06, 1.08, 0.55, [[("DA V2-S", {"size": 10, "bold": True})], [("each frame alone", {"size": 8.5})]], C_MODEL)
        m4 = c.cat(3.02, ROW3 + 0.7, 1.08, 0.55, [[("VDA-S", {"size": 10, "bold": True})], [("32-frame windows", {"size": 8.5})]], C_MODEL)
        t3 = c.tag(3.6, ROW3 - 0.03, "❄ frozen")
        a3_ = c.arrow(4.12, ROW3 + 0.33, 4.3, ROW3 + 0.33)
        a4 = c.arrow(4.12, ROW3 + 0.97, 4.3, ROW3 + 0.97)
        s3 = c.stack([P("da20"), P("da43")], 4.32, ROW3 + 0.1, 0.85, 0.48, dx=0.07, dy=-0.06)
        s4 = c.stack([P("vda20"), P("vda43")], 4.32, ROW3 + 0.74, 0.85, 0.48, dx=0.07, dy=-0.06)
        x3 = c.text(5.38, ROW3 + 0.08, 1.62, 1.2, [[("relative inverse depth", {"size": 9, "bold": True})],
                                                   [("same frames, fixed", {"size": 8.5})], [("p2–p98 norm per clip", {"size": 8.5})],
                                                   [("✓ matches official run.py", {"size": 8.5, "color": GREEN})]])
        T("B", m3, m4, t3, a3_, a4, *s3, *s4, x3)
        T("B", c.arrow(2.36, ROW1 + 0.43, 3.0, ROW1 + 0.43), c.arrow(2.45, ROW2 + 0.43, 3.0, ROW2 + 0.43),
          c.arrow(2.45, ROW3 + 0.62, 3.0, ROW3 + 0.33), c.arrow(2.45, ROW3 + 0.62, 3.0, ROW3 + 0.97))

    if "C" in parts:
        T("C", *c.panel("C", 7.2, 0.62, 3.0, 3.88, "Evaluation"))
        T("C", c.text(7.32, 0.93, 2.76, 0.2, [[("accuracy · with ground truth", {"size": 8.5, "italic": True, "color": GOLD})]]),
          c.text(7.32, ROW3 - 0.17, 2.76, 0.2, [[("temporal consistency · no depth ground truth", {"size": 8.5, "italic": True, "color": NAVY})]]))
        e1 = c.cat(7.32, ROW1 + 0.12, 2.76, 0.62, [[("disparity MAE  ", {"size": 9}), ("1.97 px", {"size": 10.5, "bold": True}),
                                                    ("   valid  ", {"size": 9}), ("76 %", {"size": 10.5, "bold": True})],
                                                   [("15 scenes, equal weight · 35.7 ms / pair", {"size": 8.5, "color": GRAY})]], C_EVAL)
        e2 = c.cat(7.32, ROW2 + 0.12, 2.76, 0.62, [[("AbsRel ", {"size": 9}), ("0.111", {"size": 10.5, "bold": True}),
                                                    ("  RMSE ", {"size": 9}), ("0.393 m", {"size": 10.5, "bold": True}),
                                                    ("  δ_{1} ", {"size": 9}), ("89.4 %", {"size": 10.5, "bold": True})],
                                                   [("654 images, per-image average", {"size": 8.5, "color": GRAY})]], C_EVAL)
        f_ = c.cat(7.32, ROW3 + 0.06, 1.25, 0.5, [[("optical flow", {"size": 9, "bold": True})], [("Farnebäck + RAFT", {"size": 8})]], C_EVAL)
        fa = c.arrow(8.59, ROW3 + 0.31, 8.8, ROW3 + 0.31)
        fm = c.cat(8.82, ROW3 + 0.06, 1.26, 0.5, [[("fwd–bwd check", {"size": 9, "bold": True})], [("< 2 px, foreground", {"size": 8})]], C_EVAL)
        fb = c.arrow(9.45, ROW3 + 0.58, 9.45, ROW3 + 0.72)
        mm = c.cat(7.32, ROW3 + 0.74, 2.76, 0.54, [[("flow-comp. error · scale jumps · long-range", {"size": 8.5})],
                                                   [("drift · edge F1 · flow error floor", {"size": 8.5})]], C_EVAL)
        ar = [c.arrow(6.62, ROW1 + 0.43, 7.3, ROW1 + 0.43), c.arrow(6.95, ROW2 + 0.43, 7.3, ROW2 + 0.43),
              c.arrow(6.95, ROW3 + 0.6, 7.3, ROW3 + 0.31)]
        T("C", e1, e2, f_, fa, fm, fb, mm, *ar)

    if "D" in parts:
        T("D", *c.panel("D", 10.35, 0.62, 2.83, 3.88, "Findings"))
        d1 = c.cat(10.47, ROW1 + 0.05, 2.6, 0.82, [[("Stereo: ", {"size": 9.5, "bold": True}),
                                                    ("lower error only by losing coverage; lighting change (PianoL 6.1 px)", {"size": 9})]],
                   C_FIND, align=PP_ALIGN.LEFT, margin=0.07)
        d2 = c.cat(10.47, ROW2 + 0.05, 2.6, 0.82, [[("Metric: ", {"size": 9.5, "bold": True}),
                                                    ("per-image scale bias: 133 / 61 of 654 images >10 % too far / near", {"size": 9})]],
                   C_FIND, align=PP_ALIGN.LEFT, margin=0.07)
        d3 = c.box(10.47, ROW3 + 0.03, 2.6, 1.25, [[("Video: ", {"size": 9.5, "bold": True}),
                                                     ("DA V2 flickers 1.8 % / frame, regionally; VDA drifts −5.4 % / −5.7 % at window seams", {"size": 9})],
                                                    [("→ Part 3 (E)", {"size": 9.5, "bold": True, "color": RED})]],
                   fill=C_FIND[0], line=C_FIND[1], lw=2.0, align=PP_ALIGN.LEFT, margin=0.07)
        ar = [c.arrow(10.1, ROW1 + 0.43, 10.45, ROW1 + 0.43), c.arrow(10.1, ROW2 + 0.43, 10.45, ROW2 + 0.43),
              c.arrow(10.1, ROW3 + 0.65, 10.45, ROW3 + 0.65)]
        T("D", d1, d2, d3, *ar)

    if "E" in parts:
        T("E", *c.panel("E", 0.15, 4.65, 9.55, 2.7, "Part 3 · Improvement A: temporal scale registration",
                        "post-processing, network unchanged"))
        T("E", c.arrow(10.6, 4.36, 9.6, 4.72, RED, 1.75))
        Y = 5.05
        st = c.stack([P("da20"), P("da43"), P("da44")], 0.28, Y + 0.25, 1.1, 0.62, dx=0.08, dy=-0.07)
        sl = c.text(0.22, Y + 1.12, 1.35, 0.5, [[("d_{t}", {"size": 10, "italic": True}), (": DA V2-S depth", {"size": 9})],
                                                [("(flickering input)", {"size": 8.5, "color": GRAY})]], align=PP_ALIGN.CENTER)
        a0 = c.arrow(1.58, Y + 0.6, 1.75, Y + 0.6)
        # (1) correspondences
        b1 = c.cat(1.77, Y, 1.85, 1.6, None, C_OURS, radius=0.06)
        b1t = c.text(1.82, Y + 0.03, 1.75, 0.27, [[("① Flow correspondences", {"size": 10, "bold": True})]], align=PP_ALIGN.CENTER)
        p43 = c.pic(P("rgb43"), 1.88, Y + 0.33, w=0.75)
        p44 = c.pic(P("rgb44"), 2.78, Y + 0.33, w=0.75)
        fl = c.arrow(2.5, Y + 0.55, 2.95, Y + 0.6, NAVY, 1.25)
        b1x = c.text(1.82, Y + 0.8, 1.75, 0.75, [[("t → t + k,  k ∈ {1, 5}", {"size": 9, "italic": True})],
                                                 [("forward–backward < 2 px", {"size": 8.5})], [("foreground pixels only", {"size": 8.5})]],
                     align=PP_ALIGN.CENTER)
        a1 = c.arrow(3.64, Y + 0.6, 3.83, Y + 0.6)
        # (2) joint solve
        b2 = c.cat(3.85, Y, 2.85, 1.6, None, C_OURS, radius=0.06)
        b2t = c.text(3.9, Y + 0.03, 2.75, 0.27, [[("② Joint scale-field solve (whole clip)", {"size": 10, "bold": True})]], align=PP_ALIGN.CENTER)
        gp = c.pic(P("grid"), 3.95, Y + 0.35, w=0.95)
        gl = c.text(3.92, Y + 0.9, 1.05, 0.3, [[("G_{t}: 6×10 log-scale", {"size": 8, "color": GRAY})]], align=PP_ALIGN.CENTER)
        eq1 = c.text(4.98, Y + 0.33, 1.7, 0.6, [[("y_{t}(x) = exp(G_{t}(x)) · d_{t}(x) + b_{t}", {"size": 9.5, "italic": True})],
                                                [("G bilinearly upsampled", {"size": 8, "color": GRAY})]], align=PP_ALIGN.CENTER)
        eq2 = c.text(3.9, Y + 1.12, 2.75, 0.45, [[("min Σ_{k}Σ_{p} |y_{t}(p) − y_{t+k}(p′)| + λ_{s}‖∇_{x}G‖² + λ_{t}‖∇_{t}G‖²",
                                                   {"size": 9, "italic": True})],
                                                 [("gauge: time-mean of G and b = 0", {"size": 8, "color": GRAY})]], align=PP_ALIGN.CENTER)
        a2 = c.arrow(6.72, Y + 0.6, 6.91, Y + 0.6)
        # (3) fusion
        b3 = c.cat(6.93, Y, 1.75, 1.6, None, C_OURS, radius=0.06)
        b3t = c.text(6.98, Y + 0.03, 1.65, 0.27, [[("③ Bidirectional fusion", {"size": 10, "bold": True})]], align=PP_ALIGN.CENTER)
        eq3 = c.text(6.98, Y + 0.35, 1.65, 1.2, [[("z_{t} = (1 − w) y_{t} + w · warp(z_{t∓1})", {"size": 9, "italic": True})],
                                                 [("w = w_{max} c_{flow} c_{rgb} c_{depth}", {"size": 9, "italic": True})],
                                                 [("forward + backward pass, averaged; occlusions → w = 0", {"size": 8, "color": GRAY})]],
                     align=PP_ALIGN.CENTER, spacing=1.15)
        a3 = c.arrow(8.7, Y + 0.6, 8.87, Y + 0.6)
        so = c.stack([P("a320"), P("a343"), P("a344")], 8.88, Y + 0.32, 0.68, 0.38, dx=0.05, dy=-0.05)
        ol = c.text(8.75, Y + 0.85, 0.95, 0.6, [[("z_{t}", {"size": 10, "italic": True})], [("stable depth", {"size": 8.5})]],
                    align=PP_ALIGN.CENTER)
        res = c.box(0.28, 6.78, 9.3, 0.45, [[("adjacent-frame error  ", {"size": 9}), ("0.0312", {"size": 10, "bold": True}),
                                             ("  →  0.0207 (②)  →  ", {"size": 9}), ("0.0155 (③)", {"size": 10, "bold": True, "color": NAVY}),
                                             ("  ≈  VDA 0.0158   ·   edge F1 vs input 0.99   ·   +9 s / 70 frames, no retraining", {"size": 9})]],
                    fill="FFFFFF", line=NAVY, lw=1.0, radius=0.3)
        T("E", *st, sl, a0, b1, b1t, p43, p44, fl, b1x, a1, b2, b2t, gp, gl, eq1, eq2, a2, b3, b3t, eq3, a3, *so, ol, res)

    if "F" in parts:
        T("F", *c.panel("F", 9.85, 4.65, 3.33, 1.25, "Also explored"))
        T("F", c.text(9.95, 4.97, 3.15, 0.9, [[("B · re-stitch VDA windows", {"size": 9, "bold": True})],
                                              [("seam drop −5.4 % → −0.2 %, long-range drift ↑", {"size": 8.5})],
                                              [("C · metric scale calibration (NYU, teammate)", {"size": 9, "bold": True})],
                                              [("one global scale: AbsRel 0.111 → 0.103", {"size": 8.5})]]))
    if "G" in parts:
        T("G", *c.panel("G", 9.85, 6.0, 3.33, 1.35, "Application"))
        T("G", c.pic(P("blur"), 9.97, 6.33, h=0.92))
        T("G", c.text(11.25, 6.33, 1.9, 0.95, [[("depth-aware background blur", {"size": 9, "bold": True})],
                                               [("NYU: done (teammate)", {"size": 8.5})], [("video: original vs A (next)", {"size": 8.5})]]))
    if "L" in parts:
        for x, cat, name in [(6.55, C_DATA, "data"), (7.25, C_MODEL, "classical / frozen model"),
                             (9.0, C_OURS, "ours (post-processing)"), (10.65, C_EVAL, "evaluation"), (11.6, C_FIND, "finding")]:
            sw = c.box(x, 0.24, 0.22, 0.16, None, fill=cat[0], line=cat[1], lw=0.75, radius=0.2)
            tx = c.text(x + 0.25, 0.18, 1.6, 0.28, [[(name, {"size": 9})]], anchor=MSO_ANCHOR.MIDDLE)
            T("L", sw, tx)
    return S


def main():
    P = make_thumbs()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    c = Canvas(s)
    c.text(0.15, 0.12, 6.0, 0.4, [[("Monocular Metric Depth & Video Consistency: project pipeline", {"size": 15, "bold": True})]])
    draw(s, P)
    out = os.path.join(V, "01_approach", "pipeline_figure.pptx")
    prs.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
