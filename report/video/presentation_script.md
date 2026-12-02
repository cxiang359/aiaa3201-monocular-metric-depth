# Midterm presentation script

从 `midterm_presentation_v3.pptx` 的备注中整理；本文件和 PPT 备注由同一份数据 `report/video/script.py` 生成，改讲稿请改那里后重新运行：

```bash
python report/video/script.py
python report/video/build_pptx.py --template <模板.pptx>
```

**合计 608 词，按 140 词/分钟约 4.3 分钟**（另有两段视频在讲话时同时播放，不额外占时间）。上限 5:00。

- `[▶n]`：在这里单击第 n 次，出现下一组内容；`[▶1]` 之前的话在本页自动动画时说。
- 第 6、12 页视频进入本页自动播放并循环，不需要点。
- 分工：Jinghan 讲第 5–8、11–13 页，Chenrui 讲其余各页；换人处讲稿里已写好交接句。

## 时间分配

| 页 | 标题 | 讲者 | 单击次数 | 词数 | 约时长 |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Monocular Metric Depth & Video Consistency | Chenrui | 0 | 29 | 12 s |
| 2 | Current Approach: Pipeline Overview | Chenrui | 5 | 51 | 22 s |
| 3 | Baseline 1 · Classical Stereo (SGBM, Middlebury) | Chenrui | 2 | 38 | 16 s |
| 4 | Baseline 2 · Metric Depth (UniDepthV2-S on NYU) | Chenrui | 3 | 38 | 16 s |
| 5 | Baseline 3 · Frame-wise vs Video Depth, Same 70 Frames | Jinghan | 4 | 46 | 20 s |
| 6 | Side by Side: Sharp Frames, but Flicker Over Time | Jinghan | 2 | 30 | 13 s |
| 7 | Why It Flickers: Large Regions Rescale Together | Jinghan | 4 | 47 | 20 s |
| 8 | Short vs Long Range: VDA Drifts at Window Seams | Jinghan | 3 | 45 | 19 s |
| 9 | Failure Cases in Every Track | Chenrui | 3 | 42 | 18 s |
| 10 | Current Limitations | Chenrui | 3 | 46 | 20 s |
| 11 | Improvement A · Diagnosis and Method | Jinghan | 3 | 62 | 27 s |
| 12 | Improvement A · Preliminary Results | Jinghan | 3 | 47 | 20 s |
| 13 | Future Improvements: Limitations → Directions | Jinghan | 5 | 61 | 26 s |
| 14 | Summary | Chenrui | 4 | 26 | 11 s |
| 15 | References | — | 0 | 0 | 0 s |

| 讲者 | 页 | 词数 | 约时长 |
| --- | --- | ---: | ---: |
| Chenrui | 1, 2, 3, 4, 9, 10, 14 | 270 | 1.9 min |
| Jinghan | 5, 6, 7, 8, 11, 12, 13 | 338 | 2.4 min |

## 逐页讲稿

### Slide 1 · Monocular Metric Depth & Video Consistency

讲者：Chenrui　｜　自动：title image fades in　｜　单击 0 次　｜　约 12 s

> Hi, I'm Chenrui, and this is Jinghan. Our project is about depth from a single camera: real distances from one photo, and depth that stays stable in a video.

提示：开场，语速放慢。

### Slide 2 · Current Approach: Pipeline Overview

讲者：Chenrui　｜　自动：—　｜　单击 5 次　｜　约 22 s

> [▶1] This is our pipeline. [▶2] For each kind of data we run a baseline: classical stereo, a single-photo model, and two video models. [▶3] Where we have ground truth, we measure accuracy; for the video, we measure stability. [▶4] Each row ends with a finding, [▶5] and Part 3 focuses on the video one: flicker.

提示：每点一次出现一块：数据 → 方法 → 评测 → 发现 → Part 3。

### Slide 3 · Baseline 1 · Classical Stereo (SGBM, Middlebury)

讲者：Chenrui　｜　自动：Teddy figure fades in　｜　单击 2 次　｜　约 16 s

> First, stereo. Like our two eyes, it compares a left and a right image. [▶1] On 15 scenes, the error is about 2 pixels, and 76 percent of pixels get an answer. [▶2] With the camera calibration, this becomes meters.

提示：▶1 三张数字卡；▶2 公式。

### Slide 4 · Baseline 2 · Metric Depth (UniDepthV2-S on NYU)

讲者：Chenrui　｜　自动：NYU figure fades in　｜　单击 3 次　｜　约 16 s

> Second, one photo in, meters out. [▶1] The model sees only the image. [▶2] On 654 indoor photos it is off by about 11 percent on average, [▶3] and takes 11 milliseconds per image on a GPU. Jinghan, over to you.

提示：结尾交给 Jinghan。

### Slide 5 · Baseline 3 · Frame-wise vs Video Depth, Same 70 Frames

讲者：Jinghan　｜　自动：RGB frame fades in　｜　单击 4 次　｜　约 20 s

> Thanks. For video, we use a 70-frame roller-coaster clip. [▶1] One model looks at each frame alone; the other looks at 32 frames together. [▶2] Our run matches the official code exactly. [▶3] But the video model needs seven times more memory. [▶4] So what do we get for that?

提示：最后一句是提问，停一下再翻页。

### Slide 6 · Side by Side: Sharp Frames, but Flicker Over Time

讲者：Jinghan　｜　自动：video starts and loops　｜　单击 2 次　｜　约 13 s

> Here is the answer. [▶1] Each frame on the left looks sharp, but watch the track: it keeps getting brighter and darker. That is flicker. [▶2] The video model is much smoother.

提示：视频自动循环，先让大家看两秒再开口。

### Slide 7 · Why It Flickers: Large Regions Rescale Together

讲者：Jinghan　｜　自动：residual figure fades in　｜　单击 4 次　｜　约 20 s

> Why does it flicker? [▶1] We line up two neighboring frames and subtract them. [▶2] For the frame-by-frame model, whole areas change together, not just the edges. [▶3] Over time, this shows up as stripes; the video model has almost none. [▶4] The biggest jump between two frames is 6 percent.

提示：▶2、▶3 出现红框，可以用手势指一下。

### Slide 8 · Short vs Long Range: VDA Drifts at Window Seams

讲者：Jinghan　｜　自动：left plot fades in　｜　单击 3 次　｜　约 19 s

> But the video model is not perfect. [▶1] Frame to frame, it is four times steadier, but over 20 frames both models drift about the same. [▶2] Across the whole clip, [▶3] it drops about 5 percent exactly where its 32-frame pieces are stitched together. Back to Chenrui.

提示：转折页：VDA 也有问题。结尾交回 Chenrui。

### Slide 9 · Failure Cases in Every Track

讲者：Chenrui　｜　自动：—　｜　单击 3 次　｜　约 18 s

> Every track has failure cases. [▶1] Stereo struggles when the lighting changes. [▶2] The photo model can get the overall distance wrong: this bookstore comes out 1.7 times too far. [▶3] And in the video, thin bars and far-away trees are hard for both models.

提示：三栏依次出现。

### Slide 10 · Current Limitations

讲者：Chenrui　｜　自动：core-gap banner zooms in　｜　单击 3 次　｜　约 20 s

> So the main gap is scale. [▶1] In video, it is not steady over time. [▶2] For single photos, it can be off overall; stereo instead trades errors for holes. [▶3] And with no video ground truth, we say more stable, not more accurate. Jinghan will show our fix.

提示：结尾交给 Jinghan。

### Slide 11 · Improvement A · Diagnosis and Method

讲者：Jinghan　｜　自动：diagnosis plot fades in　｜　单击 3 次　｜　约 27 s

> Our main improvement removes flicker without retraining. First, a test: [▶1] correcting each frame with one number removes only 8 percent of the flicker, but a 6-by-10 grid removes a third. [▶2] So the flicker differs region by region. [▶3] Our method follows this: match points between frames, fit a smooth correction map for every frame, then blend with neighbors where the match is reliable.

提示：全片最关键的一页，语速放慢。

### Slide 12 · Improvement A · Preliminary Results

讲者：Jinghan　｜　自动：comparison video starts and loops　｜　单击 3 次　｜　约 20 s

> Here is the result. [▶1] Each step helps, and the final version flickers as little as the video model, with far less memory. [▶2] The details in each frame are kept. [▶3] Two problems remain: faint stripes in the sky, and we may also remove some real changes in distance.

提示：视频自动循环；▶3 主动讲问题，引出下一页。

### Slide 13 · Future Improvements: Limitations → Directions

讲者：Jinghan　｜　自动：column headers appear　｜　单击 5 次　｜　约 26 s

> So, next steps. [▶1] The sky stripes: we will correct only the foreground. [▶2] Real motion may be removed, so we will correct only fast changes. [▶3] Edges got slightly worse, so we will stop blending at depth edges. [▶4] We tested one clip, so we will add more videos and full ablations. [▶5] Final report and demo are due December 11th. Chenrui will wrap up.

提示：每行只念“问题 + 改法”，绿色列不用念。

### Slide 14 · Summary

讲者：Chenrui　｜　自动：first arrow appears　｜　单击 4 次　｜　约 11 s

> To sum up: single images already work well, [▶1] keeping scale steady is the gap, [▶2] we measured it carefully, [▶3] and our first fix already works. [▶4] Thank you!

提示：四个箭头串起全片。

### Slide 15 · References

讲者：—　｜　自动：—　｜　单击 0 次　｜　约 0 s

> （无讲稿）

提示：不念；停留 1–2 秒或不录。

## 纯讲稿（无标记，便于通读计时）

**1.** Hi, I'm Chenrui, and this is Jinghan. Our project is about depth from a single camera: real distances from one photo, and depth that stays stable in a video.

**2.** This is our pipeline. For each kind of data we run a baseline: classical stereo, a single-photo model, and two video models. Where we have ground truth, we measure accuracy; for the video, we measure stability. Each row ends with a finding, and Part 3 focuses on the video one: flicker.

**3.** First, stereo. Like our two eyes, it compares a left and a right image. On 15 scenes, the error is about 2 pixels, and 76 percent of pixels get an answer. With the camera calibration, this becomes meters.

**4.** Second, one photo in, meters out. The model sees only the image. On 654 indoor photos it is off by about 11 percent on average, and takes 11 milliseconds per image on a GPU. Jinghan, over to you.

**5.** Thanks. For video, we use a 70-frame roller-coaster clip. One model looks at each frame alone; the other looks at 32 frames together. Our run matches the official code exactly. But the video model needs seven times more memory. So what do we get for that?

**6.** Here is the answer. Each frame on the left looks sharp, but watch the track: it keeps getting brighter and darker. That is flicker. The video model is much smoother.

**7.** Why does it flicker? We line up two neighboring frames and subtract them. For the frame-by-frame model, whole areas change together, not just the edges. Over time, this shows up as stripes; the video model has almost none. The biggest jump between two frames is 6 percent.

**8.** But the video model is not perfect. Frame to frame, it is four times steadier, but over 20 frames both models drift about the same. Across the whole clip, it drops about 5 percent exactly where its 32-frame pieces are stitched together. Back to Chenrui.

**9.** Every track has failure cases. Stereo struggles when the lighting changes. The photo model can get the overall distance wrong: this bookstore comes out 1.7 times too far. And in the video, thin bars and far-away trees are hard for both models.

**10.** So the main gap is scale. In video, it is not steady over time. For single photos, it can be off overall; stereo instead trades errors for holes. And with no video ground truth, we say more stable, not more accurate. Jinghan will show our fix.

**11.** Our main improvement removes flicker without retraining. First, a test: correcting each frame with one number removes only 8 percent of the flicker, but a 6-by-10 grid removes a third. So the flicker differs region by region. Our method follows this: match points between frames, fit a smooth correction map for every frame, then blend with neighbors where the match is reliable.

**12.** Here is the result. Each step helps, and the final version flickers as little as the video model, with far less memory. The details in each frame are kept. Two problems remain: faint stripes in the sky, and we may also remove some real changes in distance.

**13.** So, next steps. The sky stripes: we will correct only the foreground. Real motion may be removed, so we will correct only fast changes. Edges got slightly worse, so we will stop blending at depth edges. We tested one clip, so we will add more videos and full ablations. Final report and demo are due December 11th. Chenrui will wrap up.

**14.** To sum up: single images already work well, keeping scale steady is the gap, we measured it carefully, and our first fix already works. Thank you!
