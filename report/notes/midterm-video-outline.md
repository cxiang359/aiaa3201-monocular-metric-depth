# 中期展示视频：工作流梳理与逐页脚本（v2）

截止：11/17（周二）12:00，Canvas 提交，**≤ 5:00**。
素材来源：`part1b-2b` 分支（Part 1b、2b、Part 3 初样）和 `origin/part1a-2a` 分支（Part 1a 双目、Part 2a 度量深度，尚未合入 main）。
本文所有数字都能在仓库里的 JSON/MD 中找到，出处见第四节。
**所有素材已整理到 [`video/`](video/README.md)，按 Slide 分好文件夹，对照表见 `video/README.md`。**

> **2026-11-15 更新：以 PPT `video/midterm_presentation_v3.pptx` 为准（14 页，讲稿在备注中）。Part 3 只重点讲改进 A（第 11 页诊断与方法、第 12 页结果），B 和 C 降为“also explored”，队友的米制虚化 Demo 作为第 13 页的应用预览。**
> 队友在 `origin/part1a-2a` 提交了 ca17380，下文 v2 脚本因此有以下过时之处：
> - Part 3 不止 A/B：队友已完成 **改进 C · 度量尺度校准**（795 张开发图拟合一个全局倍率 0.970，测试 AbsRel 0.111 → 0.103；第二轮 0.101 但边缘 F1 0.500 → 0.445），并做了 NYU 上的米制背景虚化 Demo。PPT 里 C 不单独成页（与队友确认后再定）。
> - Part 2a 新增 H100 GPU 重跑：AbsRel 0.1108，11.3 ms/张，峰值 454 MiB（第 4 页已改用这组数字）。
> - Part 1a 新增：非遮挡区误差 1.50 px / 覆盖率 83%；PianoL 局部亮度归一化 6.1 → 2.0 px，但全场景无改善；更严格匹配只能用覆盖率换误差。
> - 第 10 页局限从 3 张改为 4 张卡片，加入“逐图米制尺度”和“双目误差与空洞的取舍”。
> - 队友的 `report/audit/EFFICIENCY.md` 留了“组员模型”一行待填，需要我们补 DA V2 / VDA 的效率口径。

---

## 一、整体 workflow（详细版）

### 1.1 总体结构

```
                        ┌──────────── 有真值：比“准不准” ────────────┐
 Part 1a  双目几何  SGBM ── Middlebury 15 对 ── 视差 MAE / 有效比例 / 耗时
 Part 2a  单图度量  UniDepthV2-S ── NYU 654 张 ── AbsRel / RMSE / δ1 / 耗时
                        └────────────────────────────────────────────┘
                        ┌──────────── 无真值：比“稳不稳” ────────────┐
 Part 1b  逐帧单目  DA V2-S ──┐
                              ├─ DAVIS 过山车 70 帧，同一输入帧、同一归一化规则
 Part 2b  视频深度  VDA-S ────┘
            ↓ 时序评测：光流补偿误差、尺度跳变、M1 长程漂移、M2 尺度/偏移拆分、
              M3 边缘稳定、M4 光流误差底、M5 未截断统计（Farnebäck + RAFT 双重复核）
                        └────────────────────────────────────────────┘
 Part 3   改进 A：DA V2 逐帧闪烁 → 低频空间校正场 + 光流融合（纯后处理）
          改进 B：VDA 窗口拼接漂移 → 因果检验 + 重新拼接（不改网络）
          → 应用 Demo（深度感知虚化）→ 报告 + depth_results.zip
```

### 1.2 每个模块的输入 → 方法 → 输出 → 证据

| 模块 | 输入 | 方法与关键设置 | 主要结果 | 证据文件 |
| --- | --- | --- | --- | --- |
| **1a 双目** | Middlebury v3 quarter-res，15 对，左视图真值 | OpenCV StereoSGBM，固定参数（5×5 窗口，P1=200，P2=800），搜索范围取标定 `ndisp`；视差→深度 `Z = f·B/(d+doffs)`；可选左右一致性诊断 | 平均视差误差 **1.97 px**，有效比例 **76.0%**，**35.7 ms/对**（CPU 单线程）；最好 Teddy 0.71 px，最差 PianoL 6.14 px | `part1/classical_stereo/results/sgbm_final/REPORT.md`、`metrics.png`、`overview.png`、`failure_cases/` |
| **2a 度量深度** | NYU Depth V2 官方测试集 654 张 | 官方 UniDepthV2 ViT-S，只输入 RGB，**不给内参、不做测试集尺度对齐**；标准裁剪，0.001–10 m | AbsRel **0.111**，RMSE **0.393 m**，δ1 **89.4%**；1.12 s/张（CPU） | `part2/metric_depth/results/nyu_test_vits/REPORT.md`、`figures/nyu_*.png`、`distribution.png` |
| **1b 逐帧单目** | `davis_rollercoaster.mp4` 全部 70 帧（只有 70 帧，不足 100），640×360 | DA V2-S，输入 518，FP32，每帧独立推理 | 单帧边缘锐利；相邻帧整体尺度平均变化 **1.8%**，最大 **6.0%**（43→44 帧），正负交替 | `results/figures/part1b_2b_davis/` |
| **2b 视频深度** | 同 70 帧 | VDA-S，FP16，32 帧窗口、10 帧参考、8 帧线性渐变拼接；与官方 `run.py` 对照 | 输出与官方 `run.py` **逐位相同**；相邻帧尺度变化 **0.5%**，光流补偿误差约为 DA V2 的一半 | `results/logs/p2b_vda_official_check.json` |
| **效率** | 同上 | RTX A6000，torch 2.1.1 + CUDA 12.1 | DA V2-S **63 ms / 375 MB**；VDA-S FP16 **83 ms / 2.7 GB**（FP32 107 ms / 3.9 GB） | `part2/video_depth/README.md` |
| **时序评测 M1–M5** | 两种方法的原始浮点深度 | 每种方法整段固定 p2–p98 归一化；只在前景、腐蚀后、前后向光流一致的像素上统计 | ① VDA 只在短程占优：间隔 20 帧时两者都约 **3.6%**；② VDA 漂移集中在拼接区：24–31 帧 **−5.4%**、46–53 帧 **−5.7%**，区外同长度仅 1.6%；③ 全局尺度+偏移只能解释 DA V2 闪烁的约 **10%**；④ 边缘稳定性两者相同（F1 0.90 / 0.89）；⑤ VDA 剩余误差≈光流本身误差 | `temporal_eval/temporal_eval.md`、`m1_drift_*.png`、`m2_scale_shift_*.png` |
| **3A 闪烁改进**（初样） | DA V2 原始深度 + 光流 | A1 每帧全局尺度/偏移；**A2 每帧 6×10 低频尺度网格**（全片联合求解，相邻帧 + 隔 5 帧对应）；A3 = A2 + 置信度加权双向光流融合 | 相邻帧误差 0.0312 → A2 **0.0207** → A3 **0.0155**（VDA 0.0158）；同帧边缘 F1 保持 0.99；求解 7 s + 1.8 s / 70 帧 | `part3/improve_a/README.md`、`a_d0_frequency.png`、`a_xt_slices.png` |
| **3B 漂移改进**（初样） | VDA 每个窗口未拼接的输出（插桩后与官方逐位相同） | 因果检验：去掉开头 5/11/16 帧重跑；B1 改用 8 帧真实重叠帧、只用前景、鲁棒损失对齐；B2 全部窗口联合求解；B3 加稀疏锚点窗口 | 下降**跟着接缝移动** → 确认是拼接造成；B1 接缝下降 −5.4% → **约 −0.3%**，最大相邻跳变 1.87% → 1.0%；但间隔 20 帧漂移 3.6% → 5.6%（新问题） | `part3/improve_b/README.md`、`causal_shift.png` |
| **应用 Demo** | — | 深度感知背景虚化，原始 / 改进 A / 改进 B 对比 | 未开始（12/2–12/8） | — |

### 1.3 贯穿全片的故事线

1. **单帧已经不错**：双目在纹理好的地方误差 < 1 px，度量模型 δ1 达 89%。
2. **问题出在时间上**：相对深度的尺度没有对齐。逐帧模型每一帧都在抖；视频模型在窗口内是稳的，但在窗口接缝处会漂。
3. **先量化，再修**：用一套带光流误差底、RAFT 复核的指标，把“抖”和“漂”各自定位清楚，再分别给出改进方案（A/B），两个方案都已有初步效果。

---

## 二、逐页脚本（14 页，约 4:55）

说明：
- **讲者 A** = 双目 + 度量深度负责人；**讲者 B** = 逐帧 + 视频深度负责人。
- 讲稿用英文（课堂展示语言），按约 140 词/分钟估算时长；每页的“页面文字”是放在幻灯片上的英文短句。
- 带 ★ 的是需要新做的素材（见第三节）。

---

### Slide 1 · 标题（0:00–0:10，讲者 A）

- **画面**：题目、组员姓名、课程名；右侧放一帧过山车 RGB 和对应深度图的拼图。
- **页面文字**：*Monocular Metric Depth & Video Consistency — Midterm Checkpoint*
- **讲稿**（约 25 词）：
  > Hi, we are Group __. Our project is monocular depth estimation: getting depth that is correct in meters from a single image, and stable over time in video.

---

### Slide 2 · 问题与技术路线（0:10–0:40，讲者 A）

- **画面** ★：1.1 的四路结构图（幻灯片版），左边一组标“accuracy, with ground truth”，右边一组标“temporal consistency, no ground truth”，底部箭头指向 Part 3。
- **页面文字**：
  - *Part 1: classical stereo (SGBM) · frame-wise mono (Depth Anything V2-S)*
  - *Part 2: metric depth (UniDepthV2-S) · video depth (Video Depth Anything-S)*
  - *Part 3: temporal scale registration (post-processing, no retraining)*
- **讲稿**（约 70 词）：
  > We work on four tracks. For accuracy, we use classical stereo as a geometric reference, and UniDepthV2 for single-image metric depth; both are scored against ground truth. For video, we compare frame-wise Depth Anything V2 with Video Depth Anything on the same frames. There is no depth ground truth for this video, so we measure temporal consistency with optical-flow-based metrics. Part 3 then targets the temporal problems we found.

---

### Slide 3 · Baseline 1：双目 SGBM（0:40–1:05，讲者 A）

- **画面**：`video/02_baseline/1a_stereo/teddy_comparison.png`（RGB / 真值视差 / 预测视差 / 误差 / 左右一致性；`overview.png` 只有 RGB，不适合）；右侧 `stereo_numbers.png`。
- **页面文字**：
  - *Middlebury v3, 15 pairs, one fixed SGBM setting*
  - *Depth: Z = f · B / (d + doffs)*
  - *Mean disparity error 1.97 px · valid 76% · 35.7 ms/pair (CPU)*
- **标注**：用箭头指出左侧无效带（搜索范围导致）和弱纹理空洞。
- **讲稿**（约 60 词）：
  > For stereo, we run OpenCV SGBM on 15 Middlebury pairs with one fixed setting, and convert disparity to meters using each scene's calibration. The mean disparity error is 1.97 pixels, with 76 percent of pixels getting a valid prediction. The left black band is caused by the disparity search range, and holes appear on low-texture regions.

---

### Slide 4 · Baseline 2：UniDepthV2 单图度量深度（1:05–1:30，讲者 A）

- **画面**：`part2/metric_depth/results/nyu_test_vits/figures/nyu_0001.png`（RGB / 真值 / 预测 / 误差）；右侧指标表。
- **页面文字**：
  - *NYU Depth V2, all 654 test images, RGB only*
  - *No GT intrinsics, no test-time scale alignment*
  - *AbsRel 0.111 · RMSE 0.393 m · δ1 89.4%*
- **讲稿**（约 60 词）：
  > For metric depth, we run the official UniDepthV2 small model on all 654 NYU test images. It only sees RGB: no camera intrinsics, and no scale fitting on the test set. It reaches an AbsRel of 0.111 and delta-one of 89 percent. This is a reproducible baseline, not a claim to exactly match the paper's numbers.

---

### Slide 5 · Baseline 3：逐帧 vs 视频深度的设置与复现（1:30–1:50，讲者 B）

- **画面**：`results/figures/part1b_2b_davis/frames.png`（几帧 RGB / DA V2 / VDA）；下方效率表。
- **页面文字**：
  - *DAVIS rollercoaster, all 70 frames, identical inputs*
  - *VDA output is bit-identical to the official run.py*
  - 效率表：

    | | ms/frame | GPU memory |
    | --- | --- | --- |
    | DA V2-S (FP32) | 63 | 375 MB |
    | VDA-S (FP16) | 83 | 2.7 GB |
- **讲稿**（约 50 词）：
  > For video, both models get exactly the same 70 frames. We checked our Video Depth Anything pipeline against the official script: the outputs are bit-identical. Video Depth Anything costs about 30 percent more time per frame and seven times more GPU memory. So the question is: what does that extra cost buy?

---

### Slide 6 · 并排视频（1:50–2:08，讲者 B）

- **画面** ★：`results/videos/part1b_2b_davis.mp4`，剪约 6 秒（建议含第 40–50 帧），三栏 RGB | DA V2 | VDA；可放慢到 0.5×。
- **页面文字**：*Relative depth, fixed normalization per clip — watch the train and track*
- **讲稿**（约 40 词）：
  > Here they are side by side. Each frame of Depth Anything V2 looks sharp, but over time the train and the track pulse brighter and darker. Video Depth Anything is visibly smoother.

---

### Slide 7 · 闪烁的定性证据（2:08–2:33，讲者 B）

- **画面**：`results/figures/part1b_2b_davis/flicker_qualitative.png`。
  - 上排：第 43 帧光流补偿残差，DA V2 整条轨道和列车都亮，VDA 基本是暗的。
  - 下排：x–t 切片放大，DA V2 有明显横条纹，VDA 是平滑过渡。
- **标注**：在上排 DA V2 圈出整条轨道；下排在 DA V2 的横条纹上画箭头。
- **页面文字**：*Residual after flow compensation (frame 43) · x–t slice: horizontal bands = flicker*
- **讲稿**（约 60 词）：
  > To see why, we warp the next frame back with optical flow and take the difference. For Depth Anything V2, the residual covers the entire track, not just edges, so the whole frame is being rescaled. In the x–t slice, where time goes down, this shows up as horizontal bands. Video Depth Anything has almost none.

---

### Slide 8 · 定量结果：短程 vs 长程（2:33–3:00，讲者 B）

- **画面**：`results/figures/part1b_2b_davis/temporal_eval/m1_drift_farneback.png`，重点用**左图**和**右图**。
- **页面文字**：
  - *Adjacent frames: scale change 1.8% vs 0.5% (max 6.0%), flow-compensated error ≈ 2× lower*
  - *At a 20-frame gap: both ≈ 3.6%*
  - *VDA drops 5.4% / 5.7% inside its window seams (gray)*
- **标注**：左图在 k=1 和 k=20 处各标一个数；右图两个灰色区域标 −5.4%、−5.7%。
- **讲稿**（约 70 词）：
  > Quantitatively, between adjacent frames Video Depth Anything changes scale by 0.5 percent, versus 1.8 percent for frame-wise inference. But on the left, the advantage disappears at longer range: at a 20-frame gap both are around 3.6 percent. On the right, its scale trajectory has a sawtooth: it drops by more than 5 percent exactly in the gray zones, where 32-frame windows are stitched together.

---

### Slide 9 · 困难案例（3:00–3:25，讲者 A 前半，讲者 B 后半）

- **画面** ★：三栏拼图。
  1. 双目：`failure_cases/PianoL_crop.png`（台灯区域，局部误差 21 px）；
  2. 度量：`nyu_0088.png`（书店，预测距离整体偏大约 1.7 倍）；
  3. 视频：`hard_cases.png` 第 1 行（细桁架）和第 3 行（远处的树和塔几乎和天空一样）。
- **页面文字**：*Stereo: lighting change & thin structures · Metric: wrong absolute scale · Video: thin truss, compressed far range*
- **讲稿**（约 60 词）：
  > **(A)** Each track has clear failure cases. Stereo breaks under lighting changes, like this lamp, and on thin leaves. UniDepthV2 can be wrong in absolute scale: in this bookstore it overestimates distance by about 1.7 times.
  > **(B)** In the video, thin truss members fail the flow consistency check, and distant trees and towers are squeezed almost to sky level.

---

### Slide 10 · 局限小结（3:25–3:35，讲者 B）

- **画面**：一张三行表或三个图标。
- **页面文字**：
  - *Frame-wise depth flickers: each frame picks its own scale, and unevenly across the image*
  - *Video depth drifts at window seams*
  - *No video ground truth → we can claim "more stable", not "more accurate"*
- **讲稿**（约 30 词）：
  > So the core limitation is temporal: the relative scale is not aligned over time. Frame-wise depth flickers, and video depth drifts at its seams.

---

### Slide 11 · 改进 A：修 DA V2 的闪烁（3:35–4:05，讲者 B）

- **画面**：左 `results/figures/part3/improve_a/a_d0_frequency.png`（左子图）；右 `a_xt_slices.png` 下排（DA V2 → A2 → A3 → VDA 的 x–t 切片）。
- **页面文字**：
  - *Diagnosis: one global scale fixes only ~8%; a coarse 6×10 grid fixes ~33% → flicker is regional and low-frequency*
  - *Method: per-frame 6×10 scale field, solved jointly over the clip with flow correspondences (k = 1, 5) + confidence-weighted fusion*
  - *Preliminary: error 0.0312 → 0.0207 (A2) → 0.0155 (A3) ≈ VDA 0.0158, no network change*
- **标注**：在 x–t 图上标“bands gone”；同时圈出 A2/A3 天空中的淡紫色条纹，写“known issue”。
- **讲稿**（约 70 词）：
  > Improvement A targets the flicker. A diagnostic showed that one global scale per frame removes only 8 percent of the error, but a coarse 6-by-10 grid removes a third, so the flicker is regional. We therefore solve a smooth per-frame scale field for the whole clip using flow correspondences, then add confidence-weighted fusion. In first tests the error drops to the level of Video Depth Anything, without retraining anything.

---

### Slide 12 · 改进 B：修 VDA 的接缝漂移（4:05–4:35，讲者 B）

- **画面**：左 `results/figures/part3/improve_b/causal_shift.png`（只放上面两行，s = 0 和 s = 11 即可）；右侧小表。
- **页面文字**：
  - *Causal test: trim the first s frames → the drops move with the seams → the stitching causes it*
  - *Official stitching: 2 reference frames, all pixels incl. sky, plain least squares*
  - *Ours: 8 real overlap frames, foreground only, robust loss; joint solve over all windows*
  - 小表：

    | | Official | Ours (B1) |
    | --- | --- | --- |
    | Drop in seam 24–31 | −5.4% | −0.3% |
    | Max adjacent jump | 1.9% | 1.0% |
    | Drift at a 20-frame gap | 3.6% | 5.6% ⚠ |
- **讲稿**（约 70 词）：
  > Improvement B targets the seams. First, a causal test: when we trim the first frames, the drops move with the seams, so they come from stitching, not from the scene. The official stitching fits scale from only two frames, including mostly sky. Using the real overlap frames, foreground only, with a robust loss, the seam drop goes from 5.4 percent to about 0.3. But long-range drift got worse, which is our next problem.

---

### Slide 13 · 下一步计划（4:35–4:52，讲者 A）

- **画面**：时间线条。
- **页面文字**：
  - *A: fix sky stripes; avoid flattening real depth changes; stability–fidelity trade-off plot*
  - *B: add long-range constraints (cross-window flow, anchor window)*
  - *All: ablations, RAFT re-check, failure cases*
  - *Metric track (optional): scale calibration fitted on the 795 training images only; boundary refinement*
  - *Demo: depth-aware background blur, original vs improved*
  - *11/18–12/2 experiments → 12/2–12/8 demo & report → 12/11 submission*
- **讲稿**（约 40 词）：
  > Next, we will fix the remaining issues in both improvements, run full ablations, and build a depth-aware blur demo to show the difference visually. The final report and code are due December 11th.

---

### Slide 14 · 总结（4:52–5:00，讲者 A）

- **页面文字**：*Single frames are good → time is the problem → we measured it → first fixes work*
- **讲稿**（约 20 词）：
  > In short: single-frame depth is strong, temporal consistency is the gap, and our first fixes already close much of it. Thank you.

**合计约 845 词**：按 140 词/分钟约 6 分钟，**需要删到约 680 词**。优先删的地方：Slide 3 中“左侧黑带”一句、Slide 9 中双目部分只留一个例子、Slide 10 整页并入 Slide 9 的最后一句、Slide 13 只讲 A/B 和 Demo。彩排一次后再定稿。

---

## 三、素材准备清单（11/15–11/16）

| # | 素材 | 负责 | 做法 |
| --- | --- | --- | --- |
| 1 | 拉取 part1a-2a 的图片 | A | `git fetch && git checkout origin/part1a-2a -- part1/classical_stereo/results part2/metric_depth/results`，或直接从 GitHub 下载 |
| 2 | ★ 四路结构图 | B | 按 1.1 重画，左“accuracy”、右“consistency”两组颜色区分 |
| 3 | ★ 6 秒并排视频片段 | B | 从 `results/videos/part1b_2b_davis.mp4` 截 40–50 帧附近，`ffmpeg -ss … -t 6 -filter:v setpts=2*PTS` 慢放 |
| 4 | ★ 困难案例三栏拼图 | A+B | PianoL crop + nyu_0088 + hard_cases 第 1、3 行 |
| 5 | 图上标注 | B | Slide 7、8、11 的箭头和数字，直接在 PPT 里画 |
| 6 | （可选）★ DA V2 vs A3 并排视频 | B | 用 `results/raw/p3_a_A3/depth.npz` 套用 `compare_visualize.py` 的出图方式，归一化沿用 DA V2 的 `norm_params.json`；这是改进 A 最直观的画面 |
| 7 | 录制 | 全体 | 1920×1080，每页单独录音再拼接，方便返工；最后检查总时长 ≤ 5:00 |

---

## 四、数字出处速查

| 数字 | 文件 |
| --- | --- |
| SGBM 1.97 px / 76.0% / 35.7 ms，PianoL ROI 21.2 px | `part1/classical_stereo/results/sgbm_final/REPORT.md`、`ANALYSIS.md`（part1a-2a 分支） |
| UniDepthV2 0.111 / 0.393 m / 89.4%，#88 中位数比 1.70 | `part2/metric_depth/results/nyu_test_vits/REPORT.md`、`ANALYSIS.md`（part1a-2a 分支） |
| 1.8% / 0.5% / 最大 6.0%（43→44） | `results/figures/part1b_2b_davis/temporal_eval/temporal_eval.md`（未截断值） |
| 间隔 20 帧 3.6%；拼接区 −5.4% / −5.7%，区外 1.6% | 同上，M1 各行 |
| 全局校正只解释约 10% | 同上，M2 “error removed by scale + shift” |
| 63 ms / 375 MB；83 ms / 2.7 GB | `part2/video_depth/README.md`、`results/logs/*timing*.json` |
| 逐位相同 | `results/logs/p2b_vda_official_check.json` |
| 8% / 33%（1×1 / 6×10 网格） | `part3/improve_a/README.md`（A-D0 表） |
| 0.0312 → 0.0207 → 0.0155，VDA 0.0158 | `results/figures/part3/improve_a/temporal_eval/temporal_eval.md` |
| −5.4% → −0.3%，1.87% → 1.0%，3.6% → 5.6% | `part3/improve_b/README.md`、`results/figures/part3/improve_b/temporal_eval/temporal_eval.md` |

注：Slide 8 用的是 Part 1b/2b 评测的数字（0.0312 / 0.0158）。改进 B 的评测掩码略有不同，同一指标是 0.0315 / 0.0161。展示时统一说“约 0.031 vs 0.016”，避免被问到不一致。

---

## 五、措辞与 Q&A 准备

**措辞规则**
- 视频部分只说 *more temporally consistent / more stable*，不说 *more accurate*，因为 DAVIS 没有深度真值。
- 颜色是每种方法各自固定的 p2–p98 归一化，不是共享的米制色标；图上注明 *relative depth*。
- Part 3 的数字标为 *preliminary*，并主动说出已知问题（天空条纹、长程漂移）。
- 双目误差单位是像素，度量深度的 AbsRel 是比值，不可直接比较。

**可能的提问与回答要点**

| 可能的问题 | 回答要点 |
| --- | --- |
| 没有真值，怎么知道是“闪烁”而不是真实深度变化？ | 光流补偿后再比较；M4 显示 DA V2 的残差是光流误差底的约 12 倍，VDA 约 6–7 倍，测到的是模型本身；方向正负交替（40 次翻转），不像镜头运动。 |
| 改进 A 会不会把镜头真实靠近也当成闪烁修掉？ | 有这个风险，是已知问题 2：间隔 20 帧的尺度变化从 3.6% 降到 0.6%，可能压平了真实变化。下一步降低长程帧对权重、对照 DA V2 的轨迹检查，并报告保真度。 |
| 为什么修好接缝后长程漂移反而变大？ | VDA 每个窗口内部有缓慢上升趋势，原来接缝处的下降恰好抵消了它；修掉下降后，上升一段段累积。下一步加入跨窗口的长程约束。 |
| 为什么不直接用 VDA，而要修 DA V2？ | VDA 显存是 7 倍（2.7 GB vs 375 MB）；改进 A 只做后处理，对 70 帧求解约 9 秒，能在不换模型的情况下拿到接近 VDA 的稳定性。 |
| UniDepth 在书店图上为什么尺度偏大？ | 单张图的绝对尺度本身是病态问题；该图距离整体偏大约 1.7 倍。我们没有用测试集真值去校准；若做尺度校准，只在 795 张训练集上拟合。 |
| 光流本身不准怎么办？ | Farnebäck 和 RAFT 两种光流都跑过，结论一致（差异约 3% 以内）；评测只用前后向一致的像素。 |
