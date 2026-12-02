"""Single source of the presentation script.

    python report/video/script.py      # -> report/video/presentation_script.md

build_pptx.py copies the same text (with the click markers) into the speaker notes, so the
script file and the deck never disagree. [▶n] = n-th click on that slide; text before [▶1] is
spoken while the slide's automatic animation plays.
"""
import os
import re

# (title, speaker, clicks, what happens automatically, script with click markers, Chinese hint)
# Speakers: Jinghan = slides 5-8 and 11-13; Chenrui = the rest. Click counts must match the deck.
SCRIPT = [
    ("Monocular Metric Depth & Video Consistency", "Chenrui", 0, "title image fades in",
     "Hi, I'm Chenrui, and this is Jinghan. Our project is about depth from a single camera: real distances from one "
     "photo, and depth that stays stable in a video.",
     "开场，语速放慢。"),
    ("Current Approach: Pipeline Overview", "Chenrui", 5, "—",
     "[▶1] This is our pipeline. [▶2] For each kind of data we run a baseline: classical stereo, a single-photo model, "
     "and two video models. [▶3] Where we have ground truth, we measure accuracy; for the video, we measure stability. "
     "[▶4] Each row ends with a finding, [▶5] and Part 3 focuses on the video one: flicker.",
     "每点一次出现一块：数据 → 方法 → 评测 → 发现 → Part 3。"),
    ("Baseline 1 · Classical Stereo (SGBM, Middlebury)", "Chenrui", 2, "Teddy figure fades in",
     "First, stereo. Like our two eyes, it compares a left and a right image. [▶1] On 15 scenes, the error is about "
     "2 pixels, and 76 percent of pixels get an answer. [▶2] With the camera calibration, this becomes meters.",
     "▶1 三张数字卡；▶2 公式。"),
    ("Baseline 2 · Metric Depth (UniDepthV2-S on NYU)", "Chenrui", 3, "NYU figure fades in",
     "Second, one photo in, meters out. [▶1] The model sees only the image. [▶2] On 654 indoor photos it is off by "
     "about 11 percent on average, [▶3] and takes 11 milliseconds per image on a GPU. Jinghan, over to you.",
     "结尾交给 Jinghan。"),
    ("Baseline 3 · Frame-wise vs Video Depth, Same 70 Frames", "Jinghan", 4, "RGB frame fades in",
     "Thanks. For video, we use a 70-frame roller-coaster clip. [▶1] One model looks at each frame alone; the other "
     "looks at 32 frames together. [▶2] Our run matches the official code exactly. [▶3] But the video model needs "
     "seven times more memory. [▶4] So what do we get for that?",
     "最后一句是提问，停一下再翻页。"),
    ("Side by Side: Sharp Frames, but Flicker Over Time", "Jinghan", 2, "video starts and loops",
     "Here is the answer. [▶1] Each frame on the left looks sharp, but watch the track: it keeps getting brighter and "
     "darker. That is flicker. [▶2] The video model is much smoother.",
     "视频自动循环，先让大家看两秒再开口。"),
    ("Why It Flickers: Large Regions Rescale Together", "Jinghan", 4, "residual figure fades in",
     "Why does it flicker? [▶1] We line up two neighboring frames and subtract them. [▶2] For the frame-by-frame "
     "model, whole areas change together, not just the edges. [▶3] Over time, this shows up as stripes; the video "
     "model has almost none. [▶4] The biggest jump between two frames is 6 percent.",
     "▶2、▶3 出现红框，可以用手势指一下。"),
    ("Short vs Long Range: VDA Drifts at Window Seams", "Jinghan", 3, "left plot fades in",
     "But the video model is not perfect. [▶1] Frame to frame, it is four times steadier, but over 20 frames both "
     "models drift about the same. [▶2] Across the whole clip, [▶3] it drops about 5 percent exactly where its "
     "32-frame pieces are stitched together. Back to Chenrui.",
     "转折页：VDA 也有问题。结尾交回 Chenrui。"),
    ("Failure Cases in Every Track", "Chenrui", 3, "—",
     "Every track has failure cases. [▶1] Stereo struggles when the lighting changes. [▶2] The photo model can get the "
     "overall distance wrong: this bookstore comes out 1.7 times too far. [▶3] And in the video, thin bars and "
     "far-away trees are hard for both models.",
     "三栏依次出现。"),
    ("Current Limitations", "Chenrui", 3, "core-gap banner zooms in",
     "So the main gap is scale. [▶1] In video, it is not steady over time. [▶2] For single photos, it can be off "
     "overall; stereo instead trades errors for holes. [▶3] And with no video ground truth, we say more stable, not "
     "more accurate. Jinghan will show our fix.",
     "结尾交给 Jinghan。"),
    ("Improvement A · Diagnosis and Method", "Jinghan", 3, "diagnosis plot fades in",
     "Our main improvement removes flicker without retraining. First, a test: [▶1] correcting each frame with one "
     "number removes only 8 percent of the flicker, but a 6-by-10 grid removes a third. [▶2] So the flicker differs "
     "region by region. [▶3] Our method follows this: match points between frames, fit a smooth correction map for "
     "every frame, then blend with neighbors where the match is reliable.",
     "全片最关键的一页，语速放慢。"),
    ("Improvement A · Preliminary Results", "Jinghan", 3, "comparison video starts and loops",
     "Here is the result. [▶1] Each step helps, and the final version flickers as little as the video model, with far "
     "less memory. [▶2] The details in each frame are kept. [▶3] Two problems remain: faint stripes in the sky, and "
     "we may also remove some real changes in distance.",
     "视频自动循环；▶3 主动讲问题，引出下一页。"),
    ("Future Improvements: Limitations → Directions", "Jinghan", 5, "column headers appear",
     "So, next steps. [▶1] The sky stripes: we will correct only the foreground. [▶2] Real motion may be removed, so "
     "we will correct only fast changes. [▶3] Edges got slightly worse, so we will stop blending at depth edges. [▶4] "
     "We tested one clip, so we will add more videos and full ablations. [▶5] Final report and demo are due December "
     "11th. Chenrui will wrap up.",
     "每行只念“问题 + 改法”，绿色列不用念。"),
    ("Summary", "Chenrui", 4, "first arrow appears",
     "To sum up: single images already work well, [▶1] keeping scale steady is the gap, [▶2] we measured it "
     "carefully, [▶3] and our first fix already works. [▶4] Thank you!",
     "四个箭头串起全片。"),
    ("References", "—", 0, "—", "", "不念；停留 1–2 秒或不录。"),
]

WPM = 140


def plain(text):
    return re.sub(r"\s*\[▶\d+\]\s*", " ", text).strip()


def words(text):
    return len(plain(text).split())


def notes_text(i):
    """Speaker-notes text for slide i (1-based), with click markers."""
    return SCRIPT[i - 1][4]


def write_md(path):
    total = sum(words(e[4]) for e in SCRIPT)
    L = ["# Midterm presentation script", "",
         "从 `midterm_presentation_v3.pptx` 的备注中整理；本文件和 PPT 备注由同一份数据 `report/video/script.py` 生成，改讲稿请改那里后重新运行：",
         "", "```bash", "python report/video/script.py", "python report/video/build_pptx.py --template <模板.pptx>", "```", "",
         f"**合计 {total} 词，按 {WPM} 词/分钟约 {total / WPM:.1f} 分钟**（另有两段视频在讲话时同时播放，不额外占时间）。上限 5:00。", "",
         "- `[▶n]`：在这里单击第 n 次，出现下一组内容；`[▶1]` 之前的话在本页自动动画时说。",
         "- 第 6、12 页视频进入本页自动播放并循环，不需要点。",
         "- 分工：Jinghan 讲第 5–8、11–13 页，Chenrui 讲其余各页；换人处讲稿里已写好交接句。", "",
         "## 时间分配", "", "| 页 | 标题 | 讲者 | 单击次数 | 词数 | 约时长 |", "| ---: | --- | --- | ---: | ---: | ---: |"]
    for i, (title, spk, clicks, auto, text, hint) in enumerate(SCRIPT, 1):
        w = words(text)
        L.append(f"| {i} | {title} | {spk} | {clicks} | {w} | {w / WPM * 60:.0f} s |")
    spk = {}
    for i, e in enumerate(SCRIPT, 1):
        if e[4]:
            d = spk.setdefault(e[1], [[], 0])
            d[0].append(str(i))
            d[1] += words(e[4])
    L += ["", "| 讲者 | 页 | 词数 | 约时长 |", "| --- | --- | ---: | ---: |"]
    for name, (pages, w) in spk.items():
        L.append(f"| {name} | {', '.join(pages)} | {w} | {w / WPM:.1f} min |")
    L += ["", "## 逐页讲稿", ""]
    for i, (title, spk, clicks, auto, text, hint) in enumerate(SCRIPT, 1):
        w = words(text)
        L += [f"### Slide {i} · {title}", "",
              f"讲者：{spk}　｜　自动：{auto}　｜　单击 {clicks} 次　｜　约 {w / WPM * 60:.0f} s", "",
              f"> {text}" if text else "> （无讲稿）", "", f"提示：{hint}", ""]
    L += ["## 纯讲稿（无标记，便于通读计时）", ""]
    for i, e in enumerate(SCRIPT, 1):
        if e[4]:
            L.append(f"**{i}.** {plain(e[4])}")
            L.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return total


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presentation_script.md")
    n = write_md(out)
    print("saved", out, n, "words")
