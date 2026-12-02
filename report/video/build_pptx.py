"""Build the midterm presentation (first draft) on top of the group's PowerPoint template.

    python report/video/build_pptx.py --template /path/to/模板.pptx

Needs python-pptx, matplotlib, Pillow, numpy. Run make_assets.py first (uses report/video/*).
Output: report/video/midterm_presentation_v3.pptx (videos are embedded).

What it does
  * keeps the template's title slide, masters and layouts; drops the other 30 template slides;
  * copies the template's title text box, gold-to-navy title rule and slide number onto every new slide;
  * draws diagrams, stat cards and timelines as native shapes so they can be animated;
  * adds a fade transition to every slide and click-by-click entrance animations;
  * starts each embedded video automatically at the step where it is discussed;
  * writes the narration into the speaker notes.
"""
import argparse
import copy
import glob
import json
import os
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lxml import etree
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V = os.path.join(ROOT, "report", "video")
ASSET = os.path.join(V, "pptx_assets")
RAW = os.path.join(ROOT, "results", "raw")
os.makedirs(ASSET, exist_ok=True)

# template palette
NAVY, NAVY_D = "174DAF", "114CB7"
GOLD, GOLD_D = "876325", "825D1C"
TAN, TAN_D = "F0EAE0", "DDCEB9"
LBLUE = "DBE1EB"
ORANGE = "C68451"
GRAY, LGRAY = "595959", "F2F2F2"
RED, GREEN = "A01010", "2E7D32"
WHITE, BLACK = "FFFFFF", "000000"
FONT = "Times New Roman"

for f in glob.glob("/usr/share/fonts/truetype/winfonts/times*.ttf") + glob.glob("C:/Windows/Fonts/times*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})

NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def rgb(h):
    return RGBColor.from_string(h)


# ======================================================================= assets for the deck
def pil_font(size, bold=False):
    for p in (["/usr/share/fonts/truetype/winfonts/timesbd.ttf"] if bold else
              ["/usr/share/fonts/truetype/winfonts/times.ttf"]):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.truetype(font_manager.findfont("DejaVu Serif"), size)


def tag(img, text, size=26):
    d = ImageDraw.Draw(img, "RGBA")
    f = pil_font(size, True)
    w = d.textlength(text, font=f)
    d.rectangle((0, 0, w + 20, size + 14), fill=(255, 255, 255, 225))
    d.text((10, 5), text, fill="black", font=f)
    return img


def hstack(imgs, gap=8, h=None):
    h = h or min(i.height for i in imgs)
    imgs = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) for i in imgs]
    out = Image.new("RGB", (sum(i.width for i in imgs) + gap * (len(imgs) - 1), h), "white")
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def colorize(v01):
    lut = (plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    return lut[np.clip(v01 * 255, 0, 255).astype(np.uint8)]


def build_assets():
    out = {}
    norm = json.load(open(os.path.join(ROOT, "results/figures/part1b_2b_davis/norm_params.json")))
    frames = np.load(os.path.join(RAW, "davis_frames/frames.npz"))["frames"]
    da2 = np.load(os.path.join(RAW, "part1b_da2/depth.npz"))["depth"]
    vda = np.load(os.path.join(RAW, "part2b_vda/depth.npz"))["depth"]
    nda, nvda = norm["DA V2-S (frame-wise)"][1], norm["VDA-S (video)"][1]

    # slide 5 thumbnails
    t = 43
    for name, arr in [("rgb43", frames[t]), ("da43", colorize(np.clip(da2[t] / nda, 0, 1))),
                      ("vda43", colorize(np.clip(vda[t] / nvda, 0, 1)))]:
        Image.fromarray(arr).save(os.path.join(ASSET, f"{name}.png"))
        out[name] = os.path.join(ASSET, f"{name}.png")

    # slide 9 composites
    from subprocess import run
    def branch_img(path):
        data = run(["git", "-C", ROOT, "show", f"origin/part1a-2a:{path}"], capture_output=True, check=True).stdout
        return Image.open(BytesIO(data)).convert("RGB")

    pl = branch_img("part1/classical_stereo/results/sgbm_final/failure_cases/PianoL_crop.png")
    st = hstack([tag(pl.crop((699, 108, 1121, 544)), "left RGB"), tag(pl.crop((699, 582, 1121, 1018)), "SGBM disparity")])
    st.save(os.path.join(ASSET, "hard_stereo.png"))
    ny = branch_img("part2/metric_depth/results/nyu_test_vits/figures/nyu_0088.png")
    top = hstack([tag(ny.crop((10, 80, 586, 511)), "RGB"), tag(ny.crop((719, 75, 1306, 515)), "GT depth")])
    bot = hstack([tag(ny.crop((5, 600, 592, 1040)), "prediction"), tag(ny.crop((719, 600, 1306, 1040)), "error")], h=top.height)
    nm = Image.new("RGB", (max(top.width, bot.width), top.height * 2 + 8), "white")
    nm.paste(top, (0, 0))
    nm.paste(bot, (0, top.height + 8))
    nm.save(os.path.join(ASSET, "hard_metric.png"))
    cells = []
    for tt in (31, 67):
        cells.append(hstack([tag(Image.fromarray(frames[tt]), f"RGB #{tt}"),
                             tag(Image.fromarray(colorize(np.clip(vda[tt] / nvda, 0, 1))), "VDA depth")]))
    grid = Image.new("RGB", (cells[0].width, cells[0].height * 2 + 8), "white")
    grid.paste(cells[0], (0, 0))
    grid.paste(cells[1], (0, cells[0].height + 8))
    grid.save(os.path.join(ASSET, "hard_video.png"))
    out.update(hard_stereo=os.path.join(ASSET, "hard_stereo.png"), hard_metric=os.path.join(ASSET, "hard_metric.png"),
               hard_video=os.path.join(ASSET, "hard_video.png"))

    # slide 11 diagnosis plot: left half of a_d0_frequency.png
    a0 = Image.open(os.path.join(V, "04_future/A_flicker/a_d0_frequency.png")).convert("RGB")
    a0.crop((0, 25, 715, 480)).save(os.path.join(ASSET, "a_d0_left.png"))
    out["a_d0"] = os.path.join(ASSET, "a_d0_left.png")

    # plots from the evaluation JSON, drawn at slide size in Times New Roman
    d = json.load(open(os.path.join(ROOT, "results/figures/part3/improve_b/temporal_eval/temporal_eval_farneback.json")))
    S, C = d["summary"], d["curves"]
    da, vd = "DA V2-S (frame-wise)", "VDA-S (video)"
    cda, cvda = "#1f77b4", "#ff7f0e"
    traj = lambda m: 100 * np.concatenate([[0.0], np.cumsum(np.asarray(C["adjacent"][m]["log_ratio_raw"], float))])
    t70 = np.arange(70)

    def shade(ax):
        for z0, z1 in [(24, 31), (46, 53)]:
            ax.axvspan(z0 - 0.5, z1 + 0.5, color="#c8c8c8", alpha=0.45, lw=0)
        ax.axvspan(67.5, 69, color="#c8c8c8", alpha=0.45, lw=0)

    fig, ax = plt.subplots(figsize=(3.6, 2.9), dpi=300)
    ks = [1, 5, 10, 20]
    for m, c, lab in [(da, cda, "DA V2-S (frame-wise)"), (vd, cvda, "VDA-S (video)")]:
        ax.plot(ks, [S[m]["M1_by_k"][str(k)]["mean_abs_scale_change_pct"] for k in ks], "o-", color=c, lw=2, ms=5, label=lab)
    ax.set_xticks(ks)
    ax.set_xlabel("frame gap k", fontsize=11)
    ax.set_ylabel("mean |scale change| (%)", fontsize=11)
    ax.set_title("Scale change vs frame gap", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSET, "m1_k.png"), facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.45, 2.9), dpi=300)
    ax.plot(t70, traj(da), color=cda, lw=1.2, alpha=0.6, label="DA V2-S (frame-wise)")
    ax.plot(t70, traj(vd), color=cvda, lw=2.4, label="VDA-S (video)")
    shade(ax)
    for zi, (z0, z1) in enumerate([(24, 31), (46, 53)]):
        ch = 100 * np.expm1(S[vd]["M1_blend_zone_change"][zi]["delta_log"])
        ax.text((z0 + z1) / 2, 8.6, f"seam\n{ch:+.1f}%", ha="center", va="top", fontsize=10, weight="bold", color="#b04a00")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-12, 9.5)
    ax.set_xlabel("frame", fontsize=11)
    ax.set_ylabel("cumulative scale vs frame 0 (%)", fontsize=10)
    ax.set_title("Scale trajectory (gray = VDA window seams)", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSET, "m1_traj.png"), facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 1.9), dpi=300)
    for m, c, lab, lw in [(vd, cvda, "official stitching", 2.2), ("B1-rob", "#2ca02c", "B1 (ours)", 2.0),
                          ("B2 joint", "#9467bd", "B2 joint (ours)", 1.5)]:
        ax.plot(t70, traj(m), color=c, lw=lw, label=lab)
    shade(ax)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-11, 9)
    ax.set_xlabel("frame", fontsize=9, labelpad=1)
    ax.set_ylabel("cum. scale (%)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left", ncol=3, frameon=False)
    ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(ASSET, "b_traj.png"), facecolor="white")
    plt.close(fig)
    out.update(m1_k=os.path.join(ASSET, "m1_k.png"), m1_traj=os.path.join(ASSET, "m1_traj.png"),
               b_traj=os.path.join(ASSET, "b_traj.png"))
    return out


# ======================================================================= shape helpers
def set_run(run, size=None, bold=None, color=None, italic=None, font=FONT):
    run.font.name = font
    rpr = run._r.get_or_add_rPr()
    for tagname in ("a:latin", "a:ea", "a:cs"):
        el = rpr.find(qn(tagname))
        if el is None:
            el = etree.SubElement(rpr, qn(tagname))
        el.set("typeface", font)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color:
        run.font.color.rgb = rgb(color)


def fill_text(tf, paras, size=14, color=BLACK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
              spacing=1.0, margins=(0.06, 0.04)):
    """paras: list of paragraphs; each is a str or a list of (text, {fmt}) runs, or (runs, {para fmt})."""
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margins[0])
    tf.margin_top = tf.margin_bottom = Inches(margins[1])
    for i, para in enumerate(paras):
        pfmt = {}
        if isinstance(para, tuple):
            para, pfmt = para
        if isinstance(para, str):
            para = [(para, {})]
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = pfmt.get("align", align)
        p.line_spacing = pfmt.get("spacing", spacing)
        if "space_before" in pfmt:
            p.space_before = Pt(pfmt["space_before"])
        for text, fmt in para:
            r = p.add_run()
            r.text = text
            set_run(r, size=fmt.get("size", size), bold=fmt.get("bold", bold), color=fmt.get("color", color),
                    italic=fmt.get("italic", False))


def box(slide, x, y, w, h, paras=None, fill=None, line=None, line_w=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        radius=0.12, dash=False, shadow=False, **text):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
        if dash:
            s.line.dash_style = 4  # dash
    else:
        s.line.fill.background()
    if not shadow:
        sp = s._element.spPr
        etree.SubElement(sp, qn("a:effectLst"))
    if paras is not None:
        fill_text(s.text_frame, paras, **text)
    return s


def tbox(slide, x, y, w, h, paras, **text):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_text(s.text_frame, paras, **text)
    return s


def pic(slide, path, x, y, w=None, h=None, border=None):
    if w and h:  # fit inside the box, centered
        iw, ih = Image.open(path).size
        s = min(w / iw, h / ih)
        ww, hh = iw * s, ih * s
        p = slide.shapes.add_picture(path, Inches(x + (w - ww) / 2), Inches(y + (h - hh) / 2), Inches(ww), Inches(hh))
    else:
        p = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if border:
        p.line.color.rgb = rgb(border)
        p.line.width = Pt(0.75)
    return p


def arrow_line(slide, x0, y0, x1, y1, color=GRAY, w=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(w)
    ln = c.line._get_or_add_ln()
    etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med")
    return c


def stat(slide, x, y, w, h, number, label, color=NAVY, num_size=26, label_size=11, fill=WHITE, line=TAN_D):
    return box(slide, x, y, w, h, [([(number, {"size": num_size, "bold": True, "color": color})], {"align": PP_ALIGN.CENTER}),
                                   ([(label, {"size": label_size, "color": GRAY})], {"align": PP_ALIGN.CENTER})],
               fill=fill, line=line, anchor=MSO_ANCHOR.MIDDLE)


def chip(slide, x, y, w, h, text, fill=TAN, line=TAN_D, color=BLACK, size=11, bold=False):
    return box(slide, x, y, w, h, [([(text, {"size": size, "bold": bold, "color": color})], {"align": PP_ALIGN.CENTER})],
               fill=fill, line=line, anchor=MSO_ANCHOR.MIDDLE, radius=0.3, margins=(0.04, 0.02))


# ======================================================================= template plumbing
class Deck:
    def __init__(self, template):
        self.prs = Presentation(template)
        tpl2 = self.prs.slides[1]
        # title text box, slide number and gold/navy rule of template slide 2
        self.title_xml = copy.deepcopy(tpl2.shapes.title._element)
        self.extra_xml = [copy.deepcopy(s._element) for s in tpl2.shapes if s.name in ("Google Shape;69;p2", "Google Shape;70;p2")]
        self.layout = tpl2.slide_layout
        # drop template slides 2..31
        sldIdLst = self.prs.slides._sldIdLst
        for sldId in list(sldIdLst)[1:]:
            self.prs.part.drop_rel(sldId.rId)
            sldIdLst.remove(sldId)

    def new(self, title, title_size=26):
        s = self.prs.slides.add_slide(self.layout)
        for ph in list(s.placeholders):
            ph._element.getparent().remove(ph._element)
        tree = s.shapes._spTree
        t = copy.deepcopy(self.title_xml)
        tree.append(t)
        for e in self.extra_xml:
            tree.append(copy.deepcopy(e))
        # replace the title text, keep the template run format
        p = t.find(".//a:p", NS)
        runs = p.findall("a:r", NS)
        for r in runs[1:]:
            p.remove(r)
        for br in p.findall("a:br", NS):
            p.remove(br)
        runs[0].find("a:t", NS).text = title
        runs[0].find("a:rPr", NS).set("sz", str(title_size * 100))
        # renumber ids so they are unique on this slide
        nid = 2
        for el in tree.iter(qn("p:cNvPr")):
            el.set("id", str(nid))
            nid += 1
        return s


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ======================================================================= animation
class Anim:
    """Collects steps for one slide and writes <p:transition> + <p:timing>.

    step(kind, items): kind = "click" (wait for click) or "auto" (start after the previous step ends).
    items: list of (shape, effect, timing, dur_ms); effect in fade / wipe / zoom / play,
           timing "with" (same moment as the previous item) or "after" (when the previous item ends).
    """

    def __init__(self, slide):
        self.slide, self.steps, self.videos = slide, [], []

    def step(self, kind, *items):
        norm = []
        for it in items:
            it = list(it) + [None] * (4 - len(it))
            shape, eff, when, dur = it
            norm.append((shape, eff or "fade", when or "with", dur or (500 if eff != "play" else 6000)))
        self.steps.append((kind, norm))
        return self

    def video(self, shape):
        self.videos.append(shape)
        return self

    def _effect(self, ids, shape, eff, node, dur):
        spid = shape.shape_id
        cid, bid = next(ids), next(ids)
        if eff == "play":
            return (f'<p:par><p:cTn id="{cid}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="{node}">'
                    f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                    f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="{bid}" dur="{dur}" fill="hold"/>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
        preset = {"fade": ("10", "0", "fade"), "wipe": ("22", "8", "wipe(left)"),
                  "wipe_down": ("22", "1", "wipe(down)"), "zoom": ("53", "16", None)}[eff]
        grp = ' grpId="0"' if self._is_sp(shape) else ""
        vis = (f'<p:set><p:cBhvr><p:cTn id="{bid}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
               f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName>'
               f'</p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>')
        if preset[2]:
            body = (f'<p:animEffect transition="in" filter="{preset[2]}"><p:cBhvr><p:cTn id="{next(ids)}" dur="{dur}"/>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>')
        else:  # zoom = scale up + fade
            body = (f'<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="{next(ids)}" dur="{dur}" fill="hold"/>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>ppt_w</p:attrName></p:attrNameLst></p:cBhvr>'
                    f'<p:tavLst><p:tav tm="0"><p:val><p:fltVal val="0"/></p:val></p:tav><p:tav tm="100000"><p:val><p:strVal val="#ppt_w"/></p:val></p:tav></p:tavLst></p:anim>'
                    f'<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="{next(ids)}" dur="{dur}" fill="hold"/>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>ppt_h</p:attrName></p:attrNameLst></p:cBhvr>'
                    f'<p:tavLst><p:tav tm="0"><p:val><p:fltVal val="0"/></p:val></p:tav><p:tav tm="100000"><p:val><p:strVal val="#ppt_h"/></p:val></p:tav></p:tavLst></p:anim>'
                    f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{next(ids)}" dur="{dur}"/>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>')
        return (f'<p:par><p:cTn id="{cid}" presetID="{preset[0]}" presetClass="entr" presetSubtype="{preset[1]}" fill="hold"{grp} nodeType="{node}">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{vis}{body}</p:childTnLst></p:cTn></p:par>')

    @staticmethod
    def _is_sp(shape):
        return shape._element.tag == qn("p:sp")

    def write(self):
        sld = self.slide._element
        for old in sld.findall(qn("p:timing")) + sld.findall(qn("p:transition")):
            sld.remove(old)
        trans = etree.fromstring(f'<p:transition xmlns:p="{NS["p"]}" spd="med"><p:fade/></p:transition>')
        clr = sld.find(qn("p:clrMapOvr"))
        (clr.addnext(trans) if clr is not None else sld.find(qn("p:cSld")).addnext(trans))
        if not self.steps and not self.videos:
            return
        counter = iter(range(3, 100000))
        groups = []
        for gi, (kind, items) in enumerate(self.steps):
            gid = next(counter)
            inner, cur, t_acc, cur_max = [], [], 0, 0
            for k, (shape, eff, when, dur) in enumerate(items):
                if k == 0:
                    node = "clickEffect" if kind == "click" else "afterEffect"
                else:
                    node = "withEffect" if when == "with" else "afterEffect"
                if k > 0 and when == "after":
                    inner.append((t_acc, cur))
                    t_acc += cur_max
                    cur, cur_max = [], 0
                cur.append((shape, eff, node, dur))
                cur_max = max(cur_max, dur)
            inner.append((t_acc, cur))
            inner_xml = ""
            for delay, effs in inner:
                pid = next(counter)
                inner_xml += (f'<p:par><p:cTn id="{pid}" fill="hold"><p:stCondLst><p:cond delay="{delay}"/></p:stCondLst><p:childTnLst>'
                              + "".join(self._effect(counter, s, e, n, d) for s, e, n, d in effs) + "</p:childTnLst></p:cTn></p:par>")
            if kind == "click":
                cond = '<p:cond delay="indefinite"/>'
            elif gi == 0:
                cond = '<p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond>'
            else:
                cond = '<p:cond delay="0"/>'
            groups.append((kind, gid, cond, inner_xml))
        # "auto" steps that follow a click step are nested into that click (PowerPoint's own layout)
        seq, merged = "", []
        for kind, gid, cond, inner_xml in groups:
            if kind == "auto" and merged:
                merged[-1][4].append(inner_xml)
            else:
                merged.append([kind, gid, cond, inner_xml, []])
        for kind, gid, cond, inner_xml, extra in merged:
            body = inner_xml if not extra else self._chain(inner_xml, extra)
            seq += f'<p:par><p:cTn id="{gid}" fill="hold"><p:stCondLst>{cond}</p:stCondLst><p:childTnLst>{body}</p:childTnLst></p:cTn></p:par>'
        vids = ""
        for v in self.videos:
            # repeatCount="indefinite" + stop on slide end = PowerPoint's "Loop until stopped"
            vids += (f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{next(counter)}" repeatCount="indefinite" fill="hold" display="0">'
                     f'<p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
                     f'<p:endCondLst><p:cond evt="onStopAudio" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:endCondLst></p:cTn>'
                     f'<p:tgtEl><p:spTgt spid="{v.shape_id}"/></p:tgtEl></p:cMediaNode></p:video>')
        bld = "".join(f'<p:bldP spid="{s.shape_id}" grpId="0" animBg="1"/>'
                      for _, items in self.steps for s, e, _, _ in items if e != "play" and self._is_sp(s))
        xml = (f'<p:timing xmlns:p="{NS["p"]}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
               f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>{seq}</p:childTnLst></p:cTn>'
               f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
               f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
               f'{vids}</p:childTnLst></p:cTn></p:par></p:tnLst>' + (f'<p:bldLst>{bld}</p:bldLst>' if bld else "") + '</p:timing>')
        trans.addnext(etree.fromstring(xml))

    @staticmethod
    def _chain(first, extras):
        """Run auto steps after the click step's last sub-step: shift their delays by the click step's duration."""
        import re
        def total(xml):
            delays = [int(d) for d in re.findall(r'<p:par><p:cTn id="\d+" fill="hold"><p:stCondLst><p:cond delay="(\d+)"/>', xml)]
            durs = [int(d) for d in re.findall(r'dur="(\d+)"', xml) if int(d) > 1]
            return (max(delays) if delays else 0) + (max(durs) if durs else 0)
        out, offset = first, total(first)
        for x in extras:
            shifted = re.sub(r'(<p:par><p:cTn id="\d+" fill="hold"><p:stCondLst><p:cond delay=")(\d+)("/>)',
                             lambda m: f"{m.group(1)}{int(m.group(2)) + offset}{m.group(3)}", x)
            out += shifted
            offset += total(x)
        return out


# ======================================================================= slides
def build(template, out_path):
    A = build_assets()
    dk = Deck(template)
    prs = dk.prs

    # ---- 1 title (template slide 1, kept) -------------------------------------------
    s = prs.slides[0]
    title_ph, sub_ph = None, None
    for sh in s.placeholders:
        if sh.placeholder_format.type in (1, 3):
            title_ph = sh
        elif sh.placeholder_format.type == 4:
            sub_ph = sh

    def retext(shape, lines):
        tf = shape.text_frame
        p0 = tf.paragraphs[0]
        r0 = p0.runs[0]._r
        for p in list(tf.paragraphs)[1:]:
            p._p.getparent().remove(p._p)
        for r in list(p0.runs)[1:]:
            p0._p.remove(r._r)
        for br in p0._p.findall(qn("a:br")):
            p0._p.remove(br)
        p0.runs[0].text = lines[0]
        for line in lines[1:]:
            np_ = copy.deepcopy(p0._p)
            np_.findall(qn("a:r"))[0].find(qn("a:t")).text = line
            tf._txBody.append(np_)

    retext(title_ph, ["Monocular Metric Depth & Video Consistency"])
    title_ph.top, title_ph.height = Inches(0.95), Inches(1.0)
    retext(sub_ph, ["Chenrui XIANG, Jinghan ZHAO", "AIAA 3201 · Project 3 · Midterm Checkpoint"])
    sub_ph.top, sub_ph.height = Inches(1.95), Inches(0.95)
    for p in sub_ph.text_frame.paragraphs:
        p.space_before = Pt(6)
    strip = pic(s, os.path.join(V, "00_title/title_rgb_depth_frame43.png"), 1.9, 3.05, w=6.2)
    cap = tbox(s, 1.9, 4.8, 6.2, 0.3, [([("RGB  →  depth (brighter = nearer) · Video Depth Anything-S on DAVIS rollercoaster",
                                       {"size": 10, "italic": True, "color": GRAY})], {"align": PP_ALIGN.CENTER})])
    an = Anim(s).step("auto", (strip, "fade", "with", 800), (cap, "fade", "with", 800))
    an.write()
    notes(s, "Hi, we are Chenrui and Jinghan. Our project is monocular depth estimation: getting depth that is "
             "correct in meters from a single image, and stable over time in video.")

    # ---- 2 approach: top half of the paper-style pipeline figure (pipeline_figure.py) -------
    import pipeline_figure as PF
    s = dk.new("Current Approach: Pipeline Overview")
    k = 0.72
    S2 = PF.draw(s, PF.make_thumbs(), ox=(10 - 13.03 * k) / 2 - 0.15 * k, oy=1.12 - 0.62 * k, k=k, fk=k, parts="ABCD")
    bA = box(s, 0.31, 4.0, 5.2, 0.66, [[("(E) Part 3 focus · A: remove frame-wise flicker", {"size": 12.5, "bold": True, "color": WHITE})],
                                        [("flow correspondences → joint 6×10 scale field → bidirectional fusion", {"size": 10, "color": WHITE})]],
             fill=ORANGE, line=None, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    bB = box(s, 5.63, 4.0, 2.0, 0.66, [[("Also explored", {"size": 11, "bold": True, "color": GRAY})],
                                         [("B · VDA seams   C · metric scale", {"size": 9.5, "color": GRAY})]],
             fill=WHITE, line="BFBFBF", dash=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    bD = box(s, 7.75, 4.0, 1.94, 0.66, [[("Application", {"size": 11, "bold": True})], [("depth-aware blur", {"size": 9.5})]],
             fill=LGRAY, line="BFBFBF", anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    an = Anim(s)
    for key in "ABCD":
        sh = S2[key]
        an.step("click", (sh[0], "fade", "with", 400), *[(x, "fade", "with", 400) for x in sh[1:]])
    an.step("click", (bA, "wipe", "with", 500), (bB, "fade", "after", 300), (bD, "fade", "after", 300))
    an.write()
    notes(s, "Our pipeline has three rows. Stereo and UniDepthV2 are scored against ground truth for accuracy; the video has "
             "no depth ground truth, so frame-wise Depth Anything V2 and Video Depth Anything are compared with "
             "optical-flow-based temporal metrics. Each row ends in a finding, and Part 3 focuses on the video one: flicker.")

    # ---- 3 stereo -------------------------------------------------------------------
    s = dk.new("Baseline 1 · Classical Stereo (SGBM, Middlebury)")
    im = pic(s, os.path.join(V, "02_baseline/1a_stereo/teddy_comparison.png"), 0.42, 1.2, w=6.0, border="BFBFBF")
    cp = tbox(s, 0.42, 4.2, 6.0, 0.28, [[("Teddy: RGB pair · GT disparity · SGBM disparity · metric depth · invalid pixels · error · left–right check",
                                          {"size": 9, "italic": True, "color": GRAY})]])
    fm = chip(s, 0.42, 4.5, 6.0, 0.36, "disparity → metric depth:   Z = f · B / (d + doffs)   (per-scene calibration)",
              fill=TAN, line=TAN_D, size=12)
    c1 = stat(s, 6.65, 1.2, 2.9, 0.92, "1.97 px", "mean disparity error · 15 scenes")
    c2 = stat(s, 6.65, 2.22, 2.9, 0.92, "76 %", "pixels with a valid prediction")
    c3 = stat(s, 6.65, 3.24, 2.9, 0.92, "35.7 ms", "per pair · CPU, 1 thread")
    nt = tbox(s, 6.65, 4.2, 2.9, 0.55, [([("non-occluded  1.50 px · 83 % valid", {"size": 10.5, "color": GRAY})], {"align": PP_ALIGN.CENTER}),
                                        ([("best Teddy 0.71 px · worst PianoL 6.14 px", {"size": 10.5, "color": GRAY})], {"align": PP_ALIGN.CENTER})])
    Anim(s).step("auto", (im, "fade", "with", 600), (cp, "fade", "with", 600)) \
        .step("click", (c1, "fade", "with", 400), (c2, "fade", "after", 400), (c3, "fade", "after", 400)) \
        .step("click", (fm, "wipe"), (nt, "fade", "with")).write()
    notes(s, "For stereo, we run SGBM on 15 Middlebury pairs with one fixed setting, and convert disparity to meters with "
             "each scene's calibration. The mean error is 1.97 pixels with 76 percent of pixels valid; on non-occluded "
             "pixels it is 1.5 pixels. The black band on the left comes from the disparity search range.")

    # ---- 4 metric depth ---------------------------------------------------------------
    s = dk.new("Baseline 2 · Metric Depth (UniDepthV2-S on NYU)")
    im = pic(s, os.path.join(V, "02_baseline/2a_metric_depth/nyu_0001_typical.png"), 0.42, 1.2, h=3.5, border="BFBFBF")
    chips = [chip(s, 5.3 + i * 1.43, 1.22, 1.35, 0.5, t, size=10.5)
             for i, t in enumerate(["654 NYU test images", "RGB only, no intrinsics", "no test-time scale fitting"])]
    st1 = stat(s, 5.3, 1.9, 1.35, 1.12, "0.111", "AbsRel ↓", num_size=22)
    st2 = stat(s, 6.73, 1.9, 1.35, 1.12, "0.393 m", "RMSE ↓", num_size=22)
    st3 = stat(s, 8.16, 1.9, 1.35, 1.12, "89.4 %", "δ1 ↑", num_size=22)
    bl = tbox(s, 5.3, 3.2, 4.25, 1.4, [[("•  Official ViT-S checkpoint, no fine-tuning", {"size": 12.5})],
                                       ([("•  Metrics per image, then averaged over all 654", {"size": 12.5})], {"space_before": 5}),
                                       ([("•  H100 FP16: 11.3 ms / image, 454 MiB, AbsRel 0.1108", {"size": 12.5})], {"space_before": 5}),
                                       ([("A reproducible baseline, not a claim to match the paper's table.",
                                          {"size": 10.5, "italic": True, "color": GRAY})], {"space_before": 8})])
    Anim(s).step("auto", (im, "fade", "with", 600)) \
        .step("click", (chips[0],), (chips[1], "fade", "after", 300), (chips[2], "fade", "after", 300)) \
        .step("click", (st1, "zoom"), (st2, "zoom", "after", 350), (st3, "zoom", "after", 350)) \
        .step("click", (bl,)).write()
    notes(s, "UniDepthV2-small runs on all 654 NYU test images, RGB only: no intrinsics and no scale fitting on the test "
             "set. AbsRel is 0.111 and delta-one 89 percent; a GPU re-run gives nearly the same scores at 11 milliseconds per image.")

    # ---- 5 video setup ------------------------------------------------------------------
    s = dk.new("Baseline 3 · Frame-wise vs Video Depth, Same 70 Frames")
    lr = tbox(s, 0.42, 1.2, 2.5, 0.3, [[("DAVIS rollercoaster, 70 frames", {"size": 11, "bold": True, "color": NAVY})]])
    r0 = pic(s, A["rgb43"], 0.42, 1.95, w=2.3, border="BFBFBF")
    rc = tbox(s, 0.42, 3.3, 2.3, 0.6, [[("same frames and reader (640×360) for both models", {"size": 10, "italic": True, "color": GRAY})]])
    ar1 = arrow_line(s, 2.78, 2.35, 3.25, 1.85, NAVY, 2)
    ar2 = arrow_line(s, 2.78, 2.8, 3.25, 3.4, NAVY, 2)
    d0 = pic(s, A["da43"], 3.3, 1.2, w=2.15, border="BFBFBF")
    dl = tbox(s, 3.3, 2.42, 2.15, 0.45, [[("DA V2-S", {"size": 11, "bold": True}), ("  each frame alone", {"size": 10.5})]])
    v0 = pic(s, A["vda43"], 3.3, 2.9, w=2.15, border="BFBFBF")
    vl = tbox(s, 3.3, 4.12, 2.15, 0.5, [[("VDA-S", {"size": 11, "bold": True}), ("  32-frame windows, temporal attention", {"size": 10.5})]])
    tb_shape = s.shapes.add_table(4, 3, Inches(5.8), Inches(1.22), Inches(3.75), Inches(1.6))
    tb = tb_shape.table
    rows = [["Method", "ms / frame", "GPU memory"], ["DA V2-S  (FP32)", "63", "375 MB"],
            ["VDA-S  (FP16)", "83", "2.7 GB"], ["VDA-S  (FP32)", "107", "3.9 GB"]]
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else ("FFFFFF" if i % 2 else LGRAY))
            fill_text(c.text_frame, [([(val, {"size": 12, "bold": i == 0 or (i == 2 and j > 0),
                                              "color": WHITE if i == 0 else BLACK})],
                                      {"align": PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE)
    tb.columns[0].width, tb.columns[1].width, tb.columns[2].width = Inches(1.55), Inches(1.0), Inches(1.2)
    tnote = tbox(s, 5.8, 2.85, 3.75, 0.3, [[("RTX A6000, input 518, whole-clip average", {"size": 9.5, "italic": True, "color": GRAY})]])
    q = box(s, 5.8, 3.2, 3.75, 0.6, [([("+30 % time, 7× memory: what does it buy?", {"size": 13, "bold": True, "color": WHITE})],
                                      {"align": PP_ALIGN.CENTER})], fill=ORANGE, anchor=MSO_ANCHOR.MIDDLE)
    bd = box(s, 5.8, 3.95, 3.75, 0.62, [([("✓ ", {"size": 13, "bold": True, "color": GREEN}),
                                          ("bit-identical to the official run.py", {"size": 12})],
                                         {"align": PP_ALIGN.CENTER})], fill=WHITE, line=GREEN, anchor=MSO_ANCHOR.MIDDLE)
    Anim(s).step("auto", (lr,), (r0,), (rc,)) \
        .step("click", (ar1, "wipe"), (d0, "fade", "after"), (dl,), (ar2, "wipe", "after"), (v0, "fade", "after"), (vl,)) \
        .step("click", (bd, "fade")) \
        .step("click", (tb_shape, "fade"), (tnote,)) \
        .step("click", (q, "zoom")).write()
    notes(s, "Both video models get the same 70 frames, and our Video Depth Anything run is bit-identical to the official "
             "script. It costs 30 percent more time and seven times more GPU memory. What does that buy?")

    # ---- 6 side-by-side video ------------------------------------------------------------
    s = dk.new("Side by Side: Sharp Frames, but Flicker Over Time")
    vid = s.shapes.add_movie(os.path.join(V, "03_results/1_side_by_side/sbs_rgb_da2_vda_halfspeed.mp4"),
                             Inches(0.4), Inches(1.25), Inches(9.2), Inches(9.2 * 408 / 1920),
                             poster_frame_image=os.path.join(V, "03_results/1_side_by_side/sbs_still_frame43.png"),
                             mime_type="video/mp4")
    k1 = box(s, 0.4, 3.45, 4.5, 1.0, [[("DA V2-S · frame-wise", {"size": 13.5, "bold": True, "color": NAVY})],
                                      [("sharp in every frame, but the train and track pulse brighter and darker", {"size": 12})]],
             fill=WHITE, line=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    k2 = box(s, 5.1, 3.45, 4.5, 1.0, [[("VDA-S · video", {"size": 13.5, "bold": True, "color": GOLD})],
                                      [("visibly smoother: same encoder + attention across 32-frame windows", {"size": 12})]],
             fill=WHITE, line=GOLD, anchor=MSO_ANCHOR.MIDDLE)
    vn = tbox(s, 0.4, 4.5, 7.5, 0.3, [[("Played at half speed",
                                        {"size": 9.5, "italic": True, "color": GRAY})]])
    Anim(s).video(vid).step("auto", (vid, "play", "with", 5900), (vn, "fade", "with", 500)) \
        .step("click", (k1, "fade")).step("click", (k2, "fade")).write()
    notes(s, "Here they are side by side. Each frame of Depth Anything V2 looks sharp, but over time the train and the track "
             "pulse brighter and darker. Video Depth Anything is visibly smoother. (The video starts automatically; click "
             "for the two captions. To replay, click the video.)")

    # ---- 7 flicker evidence ---------------------------------------------------------------
    s = dk.new("Why It Flickers: Large Regions Rescale Together")
    fpath = os.path.join(V, "03_results/2_flicker/flicker_qualitative.png")
    IW, X0, Y0, W0 = 1980, 0.4, 1.2, 6.05
    sc = W0 / IW
    im = pic(s, fpath, X0, Y0, w=W0)
    hl = lambda px0, py0, px1, py1: box(s, X0 + px0 * sc, Y0 + py0 * sc, (px1 - px0) * sc, (py1 - py0) * sc, None,
                                        fill=None, line="E00000", line_w=2.25, radius=0.1)
    h1 = hl(706, 88, 1015, 232)
    h2 = hl(706, 430, 1282, 778)
    st_ = [box(s, 6.65, 1.2 + i * 0.98, 2.95, 0.88, [[(n, {"size": 15, "bold": True, "color": GOLD}), (t, {"size": 11.5})]],
               fill=WHITE, line=TAN_D, anchor=MSO_ANCHOR.MIDDLE)
           for i, (n, t) in enumerate([("① ", "Warp frame t+1 back with optical flow and subtract"),
                                       ("② ", "DA V2: the residual covers the whole track → large areas are rescaled, but unevenly"),
                                       ("③ ", "x–t slice (time ↓): horizontal bands = flicker; VDA has almost none")])]
    m1 = stat(s, 1.24, 3.9, 1.95, 0.8, "1.8 % / 0.5 %", "scale change per frame", num_size=15, label_size=9.5)
    m2 = stat(s, 3.62, 3.9, 1.95, 0.8, "6.0 %", "max jump (frame 43→44)", num_size=15, label_size=9.5, color=RED)
    Anim(s).step("auto", (im, "fade", "with", 600)) \
        .step("click", (st_[0],)) \
        .step("click", (st_[1],), (h1, "zoom", "after", 400)) \
        .step("click", (st_[2],), (h2, "zoom", "after", 400)) \
        .step("click", (m1,), (m2, "fade", "after", 300)).write()
    notes(s, "We warp the next frame back with optical flow and subtract. For Depth Anything V2 the residual covers the whole "
             "track, not just edges, so the whole frame is rescaled. In the x–t slice this shows up as horizontal bands; "
             "Video Depth Anything has almost none.")

    # ---- 8 drift ------------------------------------------------------------------------
    s = dk.new("Short vs Long Range: VDA Drifts at Window Seams")
    pk = pic(s, A["m1_k"], 0.4, 1.17, w=3.6)
    ptj = pic(s, A["m1_traj"], 4.15, 1.17, w=5.45)
    q1 = chip(s, 0.4, 4.15, 2.95, 0.5, "k = 1:  1.8 %  vs  0.5 %  (VDA wins)", fill=LBLUE, line=NAVY, size=12)
    q2 = chip(s, 3.5, 4.15, 2.95, 0.5, "k = 20:  both ≈ 3.6 %  (advantage gone)", fill=LBLUE, line=NAVY, size=12)
    q3 = chip(s, 6.6, 4.15, 2.95, 0.5, "seams −5.4 % / −5.7 %  (else 1.6 %)", fill="FDE9E7", line=RED, size=12, color=RED)
    Anim(s).step("auto", (pk, "fade", "with", 600)) \
        .step("click", (q1,), (q2, "fade", "after")) \
        .step("click", (ptj, "wipe", "with", 900)) \
        .step("click", (q3, "zoom")).write()
    notes(s, "Between adjacent frames, Video Depth Anything changes scale by 0.5 percent versus 1.8. But at a 20-frame gap "
             "both are around 3.6 percent. And its trajectory drops by more than 5 percent exactly in the gray zones, where "
             "32-frame windows are stitched together.")

    # ---- 9 hard cases ---------------------------------------------------------------------
    s = dk.new("Failure Cases in Every Track")
    cols = [("Stereo · Middlebury PianoL", A["hard_stereo"],
             [("Lighting change: ", {"size": 11}), ("ROI error 21 px", {"size": 11, "bold": True, "color": RED}),
              ("; local normalization fixes PianoL (6.1 → 2.0 px) but not all 15 scenes", {"size": 11})]),
            ("Metric depth · NYU #88", A["hard_metric"],
             [("Absolute scale is wrong: ", {"size": 11}), ("~1.7× too far (AbsRel 0.62)", {"size": 11, "bold": True, "color": RED})]),
            ("Video · DAVIS rollercoaster", A["hard_video"],
             [("Thin truss fails flow checks; ", {"size": 11}), ("far trees & tower squeezed to sky level", {"size": 11, "bold": True, "color": RED})])]
    an = Anim(s)
    for i, (head, path, txt) in enumerate(cols):
        x = 0.4 + i * 3.1
        hd = chip(s, x, 1.2, 2.95, 0.4, head, fill=NAVY, line=None, color=WHITE, size=12, bold=True)
        frame = box(s, x, 1.68, 2.95, 2.2, None, fill="FAFAFA", line="D9D9D9", radius=0.04)
        ph = pic(s, path, x + 0.06, 1.72, w=2.83, h=2.12)
        tx = tbox(s, x, 3.95, 2.95, 0.75, [txt])
        an.step("click", (hd,), (frame, "fade", "with"), (ph, "fade", "with"), (tx, "fade", "after", 400))
    an.write()
    notes(s, "Each track fails somewhere. Stereo breaks under a lighting change; local normalization fixes this scene but "
             "not the others. UniDepthV2 can miss absolute scale: this bookstore is 1.7 times too far. In the video, thin "
             "truss members and distant trees are hard for both models.")

    # ---- 10 limitations -------------------------------------------------------------------
    s = dk.new("Current Limitations")
    qt = box(s, 0.9, 1.22, 8.2, 0.82, [([("The core gap is scale, in video and metric depth;", {"size": 18, "bold": True, "color": NAVY})],
                                         {"align": PP_ALIGN.CENTER}),
                                        ([("Stereo has a different, matching problem.", {"size": 18, "bold": True, "color": NAVY})],
                                         {"align": PP_ALIGN.CENTER})],
             fill=TAN, line=GOLD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5, anchor=MSO_ANCHOR.MIDDLE)
    cards = []
    for i, (num, head, body) in enumerate([
            ("01", "Frame-wise flicker", "Each frame picks its own scale, unevenly across the image; one global scale explains ~10 %."),
            ("02", "Seam drift (VDA)", "32-frame windows are stitched from 2 frames by plain least squares, mostly on sky."),
            ("03", "Per-image metric scale", "UniDepthV2 is >10 % too far on 133 and >10 % too near on 61 of 654 test images."),
            ("04", "Stereo: error vs holes", "Stricter matching lowers error only by dropping coverage: 1.81 px @ 74 % vs 2.36 px @ 79 %.")]):
        x = 0.4 + i * 2.3
        cards.append(box(s, x, 2.3, 2.2, 1.95, [[(num, {"size": 24, "bold": True, "color": ORANGE if i < 2 else GOLD})],
                                              [(head, {"size": 13, "bold": True})],
                                              ([(body, {"size": 11, "color": GRAY})], {"space_before": 4})],
                         fill=WHITE, line=TAN_D, anchor=MSO_ANCHOR.TOP, margins=(0.12, 0.1)))
    gtn = tbox(s, 0.4, 4.32, 9.2, 0.32, [([("No video ground truth → for video we claim “more stable”, not “more accurate”.",
                                            {"size": 11, "italic": True, "color": GRAY})], {"align": PP_ALIGN.CENTER})])
    Anim(s).step("auto", (qt, "zoom", "with", 600)) \
        .step("click", (cards[0],), (cards[1], "fade", "after", 400)) \
        .step("click", (cards[2],), (cards[3], "fade", "after", 400)).step("click", (gtn,)).write()
    notes(s, "So the core gap is scale: it is not aligned over time in video, and not right for every image in metric depth. "
             "Stereo can only trade error against coverage. And without video ground truth, we claim more stable, not more accurate.")

    # ---- 11 improvement A: diagnosis and method ----------------------------------------------
    s = dk.new("Improvement A · Diagnosis and Method")
    la1 = tbox(s, 0.4, 1.15, 4.6, 0.3, [[("1  Where is the flicker? (oracle test)", {"size": 13, "bold": True, "color": NAVY})]])
    pd = pic(s, A["a_d0"], 0.4, 1.5, w=3.3, border="D9D9D9")
    dt = tbox(s, 3.8, 1.55, 1.3, 2.0, [[("1 global scale", {"size": 10.5, "color": GRAY})], [("8 %", {"size": 20, "bold": True})],
                                        ([("6×10 grid", {"size": 10.5, "color": GRAY})], {"space_before": 6}),
                                        [("33 %", {"size": 20, "bold": True, "color": NAVY})],
                                        ([("of the error removed", {"size": 10, "color": GRAY})], {"space_before": 4})])
    dc = box(s, 0.4, 3.85, 4.7, 0.75, [[("→ the flicker is ", {"size": 12.5}), ("regional and low-frequency", {"size": 12.5, "bold": True, "color": ORANGE}),
                                        (", so one scale per frame is not enough", {"size": 12.5})]],
             fill=TAN, line=TAN_D, anchor=MSO_ANCHOR.MIDDLE)
    la2 = tbox(s, 5.35, 1.15, 4.25, 0.3, [[("2  Method: post-processing only", {"size": 13, "bold": True, "color": NAVY})]])
    steps_ = [("DA V2-S depth", "70 frames, network unchanged", LGRAY, "BFBFBF"),
              ("Flow correspondences", "k = 1 and 5, forward–backward check", LBLUE, NAVY),
              ("Joint solve over the clip", "6×10 log-scale field + shift per frame, L1 + smoothness", LBLUE, NAVY),
              ("Fusion (A3)", "bidirectional, confidence-weighted", "FFF6E0", GOLD)]
    mc, ma = [], []
    for i, (h_, b_, f_, l_) in enumerate(steps_):
        y = 1.5 + i * 0.8
        mc.append(box(s, 5.35, y, 4.25, 0.6, [([(h_, {"size": 12, "bold": True}), ("   " + b_, {"size": 10.5, "color": GRAY})],
                                               {"align": PP_ALIGN.CENTER})], fill=f_, line=l_, anchor=MSO_ANCHOR.MIDDLE))
        if i:
            ma.append(arrow_line(s, 7.475, y - 0.19, 7.475, y - 0.01, GOLD, 1.75))
    mn = tbox(s, 5.35, 4.7, 4.25, 0.3, [([("~9 s extra for 70 frames · almost no extra GPU memory", {"size": 10, "italic": True, "color": GRAY})],
                                         {"align": PP_ALIGN.CENTER})])
    Anim(s).step("auto", (la1,), (pd, "fade", "with", 600)) \
        .step("click", (dt, "fade")) \
        .step("click", (dc, "wipe")) \
        .step("click", (la2,), (mc[0], "fade", "after", 350), (ma[0], "wipe_down", "after", 250), (mc[1], "fade", "after", 350),
              (ma[1], "wipe_down", "after", 250), (mc[2], "fade", "after", 350), (ma[2], "wipe_down", "after", 250),
              (mc[3], "zoom", "after", 400), (mn, "fade", "after")).write()
    notes(s, "Part 3 focuses on one improvement: removing the frame-wise flicker. An oracle test shows that one global scale "
             "per frame removes only 8 percent of the error, but a coarse 6-by-10 grid removes a third, so the flicker is "
             "regional. We therefore solve a smooth scale field per frame, jointly over the clip from flow matches, and then "
             "fuse neighbouring frames by confidence. The network is untouched.")

    # ---- 12 improvement A: results ---------------------------------------------------------
    s = dk.new("Improvement A · Preliminary Results")
    vA = s.shapes.add_movie(os.path.join(V, "04_future/A_flicker/a_compare_2x2_halfspeed.mp4"),
                            Inches(0.4), Inches(1.15), Inches(5.45), Inches(5.45 * 1128 / 1920),
                            poster_frame_image=os.path.join(V, "04_future/A_flicker/a_compare_still_frame43.png"),
                            mime_type="video/mp4")
    vc = tbox(s, 0.4, 4.38, 5.45, 0.28, [[("Half speed · DA V2 and A3 share DA V2's normalization", {"size": 9.5, "italic": True, "color": GRAY})]])
    rl = tbox(s, 6.05, 1.12, 3.55, 0.3, [[("Adjacent-frame error ↓  (ablation)", {"size": 12, "bold": True, "color": NAVY})]])
    tshape = s.shapes.add_table(6, 2, Inches(6.05), Inches(1.45), Inches(3.55), Inches(1.85))
    ttb = tshape.table
    trows = [["Method", "Error"], ["DA V2-S (input)", "0.0312"], ["A1  one scale / frame", "0.0284"],
             ["A2  6×10 scale field", "0.0207"], ["A3  A2 + fusion", "0.0155"], ["VDA-S (reference)", "0.0158"]]
    for i, row in enumerate(trows):
        for j, val in enumerate(row):
            c = ttb.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(NAVY if i == 0 else ("E3F2E1" if i == 4 else ("FFFFFF" if i % 2 else LGRAY)))
            fill_text(c.text_frame, [([(val, {"size": 11.5, "bold": i in (0, 4), "color": WHITE if i == 0 else BLACK,
                                              "italic": i == 5})],
                                      {"align": PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER})], anchor=MSO_ANCHOR.MIDDLE)
    ttb.columns[0].width, ttb.columns[1].width = Inches(2.45), Inches(1.1)
    ok_ = chip(s, 6.05, 3.42, 3.55, 0.42, "✓ structure kept: same-frame edge F1 0.99", fill="E8F5E9", line=GREEN, color=GREEN, size=11.5, bold=True)
    rk = box(s, 6.05, 3.95, 3.55, 0.72, [[("Open: ", {"size": 11, "bold": True, "color": RED}),
                                          ("faint sky stripes; may flatten real depth change (20-frame scale change 3.6 % → 0.6 %)", {"size": 11})]],
             fill="FDE9E7", line=RED, anchor=MSO_ANCHOR.MIDDLE)
    Anim(s).video(vA).step("auto", (vA, "play", "with", 5900), (vc, "fade", "with", 500)) \
        .step("click", (rl,), (tshape, "fade", "with", 500)) \
        .step("click", (ok_, "zoom")) \
        .step("click", (rk, "fade")).write()
    notes(s, "Here is the result. Each step helps: one scale per frame barely helps, the scale field halves the gap, and "
             "fusion brings the error to 0.0155, on par with Video Depth Anything at a fraction of its memory. Frame structure "
             "is kept. Two open questions: faint stripes in the sky, and whether we also flatten real depth changes.")

    # ---- 13 future improvements: A's limitations -> concrete directions -> success check -------
    s = dk.new("Future Improvements: Limitations → Directions")
    hdr = [(0.4, 3.45, "Limitation of A  (evidence)", RED), (4.12, 3.3, "Concrete direction", NAVY),
           (7.6, 2.0, "Success check", GREEN)]
    hs = [tbox(s, x, 1.13, w, 0.28, [[(t, {"size": 11.5, "bold": True, "color": c})]]) for x, w, t, c in hdr]
    rows13 = [
        ("① Sky stripes", "the per-frame shift is added to the whole frame, so the sky (= 0) gets faint bands in frames 35–65",
         "apply the shift to the foreground only, or drop it (scale-only variant)",
         "sky stays 0; x–t slice clean; error ≤ 0.016"),
        ("② May flatten real motion", "20-frame scale change 0.6 % vs 3.6 % for both DA V2 and VDA: real approach / retreat is removed too",
         "penalize only fast changes (G minus its own moving average); down-weight the k = 5 pairs",
         "20-frame change close to VDA; adjacent error still ≤ 0.016"),
        ("③ Edges between frames", "inter-frame edge F1 drops 0.902 → 0.883 (A3)",
         "edge-aware fusion: no blending across depth edges; test whether the shift causes it",
         "edge F1 ≥ input (0.90)"),
        ("④ One clip, offline", "all numbers from one 70-frame clip; the solve needs the whole clip (~9 s)",
         "3–5 more DAVIS clips; ablate grid (3×5, 12×20), smoothness, fusion weight; causal version (past frames only)",
         "same ranking on every clip; cost table"),
    ]
    row_shapes = []
    for i, (name, ev, fix, chk) in enumerate(rows13):
        y = 1.45 + i * 0.74
        lim = box(s, 0.4, y, 3.45, 0.66, [[(name, {"size": 11.5, "bold": True, "color": RED})], [(ev, {"size": 9.5})]],
                  fill="FDE9E7", line="E8B4B0", anchor=MSO_ANCHOR.MIDDLE, margins=(0.08, 0.03), radius=0.08)
        ar_ = arrow_line(s, 3.88, y + 0.33, 4.09, y + 0.33, GOLD, 2.0)
        fx = box(s, 4.12, y, 3.3, 0.66, [[(fix, {"size": 10.5})]], fill=LBLUE, line="9DB3D9", anchor=MSO_ANCHOR.MIDDLE,
                 margins=(0.08, 0.03), radius=0.08)
        ck = box(s, 7.6, y, 2.0, 0.66, [[(chk, {"size": 9.5, "color": GREEN})]], fill="E8F5E9", line="A5D6A7",
                 anchor=MSO_ANCHOR.MIDDLE, margins=(0.07, 0.03), radius=0.08)
        row_shapes.append((lim, ar_, fx, ck))
    plan = [("11/18–11/24", "fix ① ②"), ("11/25–12/2", "③ ④ + ablations"), ("12/2–12/8", "demo + report"), ("12/11", "final submission")]
    pc = []
    for i, (d_, t_) in enumerate(plan):
        x = 0.4 + i * 2.32
        pc.append(box(s, x, 4.45, 2.2, 0.42, [([(d_ + "  ", {"size": 10, "bold": True, "color": GOLD}), (t_, {"size": 10})],
                                               {"align": PP_ALIGN.CENTER})],
                      fill=WHITE if i < 3 else TAN, line=TAN_D, anchor=MSO_ANCHOR.MIDDLE, radius=0.3, margins=(0.03, 0.0)))
    an = Anim(s).step("auto", *[(h_, "fade", "with", 500) for h_ in hs])
    for lim, ar_, fx, ck in row_shapes:
        an.step("click", (lim, "fade", "with", 400), (ar_, "wipe", "after", 250), (fx, "fade", "after", 400), (ck, "fade", "after", 400))
    an.step("click", (pc[0], "wipe", "with", 400), *[(p_, "wipe", "after", 300) for p_ in pc[1:]])
    an.write()

    # ---- 14 summary -------------------------------------------------------------------------
    s = dk.new("Summary")
    steps = [("Single frames\nare good", "Stereo 1.97 px\nUniDepthV2 δ1 89 %", TAN, BLACK),
             ("Scale is\nthe problem", "video: flicker & seam drift\nmetric: scale off per image", "E9D9C3", BLACK),
             ("We\nmeasured it", "flow-based metrics, error floor,\nFarnebäck + RAFT", "9DB3D9", BLACK),
             ("First fix\nworks", "A: flicker error 0.031 → 0.016\non par with VDA, no retraining", NAVY, WHITE)]
    an = Anim(s)
    for i, (head, fact, col, tcol) in enumerate(steps):
        x = 0.4 + i * 2.27
        ch = box(s, x, 1.45, 2.38, 1.0, [([(head, {"size": 13.5, "bold": True, "color": tcol})], {"align": PP_ALIGN.CENTER})],
                 fill=col, line=None, shape=MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON, anchor=MSO_ANCHOR.MIDDLE,
                 margins=(0.0, 0.0))
        ch.text_frame.margin_left = Inches(0.25 if i else 0.05)
        ft = tbox(s, x + 0.05, 2.6, 2.2, 1.1, [([(fact, {"size": 11.5, "color": GRAY})], {"align": PP_ALIGN.CENTER})])
        an.step("auto" if i == 0 else "click", (ch, "wipe", "with", 500), (ft, "fade", "after", 400))
    ty = tbox(s, 0.4, 3.85, 9.2, 0.7, [([("Thank you!", {"size": 30, "bold": True, "color": GOLD})], {"align": PP_ALIGN.CENTER})])
    an.step("click", (ty, "zoom", "with", 600))
    an.write()
    notes(s, "In short: single frames are good, scale consistency is the gap, and our first fix already closes much of it. "
             "Thank you.")

    # ---- references: footer on every slide that uses a work + a final references slide ------
    REFS = [
        ("Hirschmüller", "H. Hirschmüller. Stereo Processing by Semiglobal Matching and Mutual Information. TPAMI, 2008.", "SGBM, TPAMI 2008"),
        ("Scharstein", "D. Scharstein et al. High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth. GCPR, 2014.", "Middlebury v3, GCPR 2014"),
        ("Piccinelli", "L. Piccinelli et al. UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler. arXiv:2502.20110, 2025.", "UniDepthV2, arXiv 2025"),
        ("Silberman", "N. Silberman et al. Indoor Segmentation and Support Inference from RGBD Images. ECCV, 2012.", "NYU Depth V2, ECCV 2012"),
        ("Yang", "L. Yang et al. Depth Anything V2. NeurIPS, 2024.", "Depth Anything V2, NeurIPS 2024"),
        ("Chen", "S. Chen et al. Video Depth Anything: Consistent Depth Estimation for Super-Long Videos. CVPR, 2025.", "Video Depth Anything, CVPR 2025"),
        ("Perazzi", "F. Perazzi et al. A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation. CVPR, 2016.", "DAVIS, CVPR 2016"),
        ("Ranftl", "R. Ranftl et al. Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer. TPAMI, 2022.", "MiDaS (affine-invariant depth), TPAMI 2022"),
        ("Farnebäck", "G. Farnebäck. Two-Frame Motion Estimation Based on Polynomial Expansion. SCIA, 2003.", "Farnebäck flow, SCIA 2003"),
        ("Teed", "Z. Teed and J. Deng. RAFT: Recurrent All-Pairs Field Transforms for Optical Flow. ECCV, 2020.", "RAFT, ECCV 2020"),
        ("Sundaram", "N. Sundaram et al. Dense Point Trajectories by GPU-Accelerated Large Displacement Optical Flow. ECCV, 2010.", "forward–backward check, ECCV 2010"),
        ("Lai", "W.-S. Lai et al. Learning Blind Video Temporal Consistency. ECCV, 2018.", "flow-warping error, ECCV 2018"),
        ("Bonneel", "N. Bonneel et al. Blind Video Temporal Consistency. ACM TOG (SIGGRAPH Asia), 2015.", "blind temporal consistency, TOG 2015"),
        ("Kopf", "J. Kopf et al. Robust Consistent Video Depth Estimation. CVPR, 2021.", "spatially varying alignment, CVPR 2021"),
        ("Ke", "B. Ke et al. Video Depth without Video Models (RollingDepth). CVPR, 2025.", "RollingDepth, CVPR 2025"),
    ]
    use = {2: [1, 2, 3, 4, 5, 6, 7, 9, 10], 3: [1, 2], 4: [3, 4], 5: [5, 6, 7], 6: [5, 6], 7: [8, 9, 12],
           8: [6, 10, 11], 9: [2, 4, 7], 10: [6, 8], 11: [11, 13, 14], 12: [6, 12], 13: [6, 7]}
    slides = list(prs.slides)
    for idx, ids in use.items():
        s = slides[idx - 1]
        if idx == 2:  # many works: names only
            txt = "   ".join(f"[{i}] {REFS[i - 1][2].split(',')[0]}" for i in ids)
            paras = [[(txt, {"size": 7.5, "color": GRAY})]]
        else:
            paras = [[(f"[{i}] {REFS[i - 1][0]} et al., {REFS[i - 1][2]}".replace("Hirschmüller et al.", "Hirschmüller")
                       .replace("Farnebäck et al.", "Farnebäck").replace("Teed et al.", "Teed & Deng"), {"size": 7.5, "color": GRAY})]
                     for i in ids]
            paras = [[(" · ".join(p[0][0] for p in paras), {"size": 7.5, "color": GRAY})]]
        tbox(s, 0.4, 5.02, 7.95, 0.3, paras, anchor=MSO_ANCHOR.TOP, margins=(0.02, 0.0))

    s = dk.new("References")
    half = (len(REFS) + 1) // 2
    for col, chunk in enumerate([REFS[:half], REFS[half:]]):
        base = col * half
        tbox(s, 0.4 + col * 4.65, 1.2, 4.5, 3.75,
             [([(f"[{base + i + 1}]  ", {"size": 9.5, "bold": True, "color": NAVY}), (r[1], {"size": 9.5})],
               {"space_before": 3 if i else 0}) for i, r in enumerate(chunk)])
    tbox(s, 0.4, 4.95, 9.2, 0.3, [[("Code: official Depth-Anything-V2, Video-Depth-Anything (commit 4f5ae23) and UniDepth repositories; "
                                    "OpenCV StereoSGBM / Farnebäck; torchvision RAFT.", {"size": 8, "italic": True, "color": GRAY})]])
    Anim(s).write()

    # speaker notes: single source in script.py (overrides the per-slide notes() calls above)
    import script as SC
    assert len(prs.slides) == len(SC.SCRIPT), "script.py and the deck have different slide counts"
    for i, s_ in enumerate(prs.slides, 1):
        notes(s_, SC.notes_text(i))

    prs.save(out_path)
    print("saved", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", default=os.path.join(V, "midterm_presentation_v3.pptx"))
    a = ap.parse_args()
    build(a.template, a.out)
