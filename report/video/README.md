# 中期展示视频素材

对应讲稿：[`../midterm-video-outline.md`](../midterm-video-outline.md)。**以 PPT v3 为准（14 页，Part 3 只重点讲改进 A）**，讲稿原文在 PPT 备注里。
所有素材都由 `make_assets.py` 生成或复制，重新生成：

```bash
pip install imageio imageio-ffmpeg     # 只有视频需要
python report/video/make_assets.py     # 在仓库根目录运行，约 15 秒
```

- Part 1a / 2a 的图直接从 `origin/part1a-2a` 分支读取（`git show`），不需要先合并。
- 视频和标题图需要原始深度：`results/raw/{davis_frames,part1b_da2,part2b_vda,p3_a_A3}/*.npz`，已从服务器拷到本机（git 忽略）。
- 文件名带 `backup_` 的是备用素材，正常不用；其余都是讲稿里直接用到的。
- `*.mp4` 被 `.gitignore` 忽略，不会进 git；需要分享时直接发文件，或重新运行脚本。
- ★ = 新生成的素材；其余是仓库已有图片的副本。

## PPT 初版

`midterm_presentation_v3.pptx`：按组内模板（`模板.pptx`）排版的 14 页版本，嵌入了两段视频，备注里是每页英文讲稿。重新生成：

```bash
pip install python-pptx
python report/video/build_pptx.py --template "/mnt/c/Users/30528/Desktop/模板.pptx"
```

- 保留模板标题页、母版（校徽水印、底部色条、页码）和标题样式；其余模板页删除。
- 流程图、数字卡、时间线、总结箭头是原生形状，可以直接在 PowerPoint 里改字和配色。
- 每页淡入切换；元素按讲稿顺序**单击出现**；第 6 页和第 12 页的视频进入该页即自动播放，并**循环播放直到离开本页**（PowerPoint 的“循环播放，直到停止”）。
- 参考文献：用到文献的页在左下角标注 [n]，第 15 页为 References 总表（15 篇）；编号和条目写在 `build_pptx.py` 的 `REFS` 里，改动时两处同步。
- 生成用的中间图在 `pptx_assets/`（缩略图、困难案例拼图、按 Times New Roman 重画的曲线图）。

## 目录与 Slide 对应

v3（2026-11-15）同步了队友 `origin/part1a-2a` 的提交 `ca17380`，并改为只重点讲改进 A：A 占两页（第 11 页诊断与方法、第 12 页结果），B 和 C 只在第 2 页和时间线里各提一句，队友的米制虚化 Demo 放在第 13 页作为应用预览。

```
00_title/            Slide 1、14
01_approach/         Slide 2      要求① Current Approach
02_baseline/         Slide 3–5    要求② Baseline Implementation
  1a_stereo/           Slide 3
  2a_metric_depth/     Slide 4
  1b2b_video_setup/    Slide 5
03_results/          Slide 6–9    要求③ Visualization & Preliminary Results
  1_side_by_side/      Slide 6
  2_flicker/           Slide 7
  3_drift/             Slide 8
  4_hard_cases/        Slide 9
04_future/           Slide 10–13  要求④ Future Improvements
  A_flicker/           Slide 11–12（重点）
  B_drift/             备用（PPT 中已不单独成页）
  C_metric_calibration/ Slide 13 只用虚化 Demo 一张，其余备用
  plan/                Slide 13（PPT 里用原生形状重画）
```

### 00_title — Slide 1 标题 / Slide 14 总结

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| ★ `title_rgb_depth_frame43.png` | 第 43 帧 RGB 和 VDA 深度并排（1920×540） | 标题页下半部分或背景；总结页可复用 |

### 01_approach — Slide 2 技术路线（论文风格流程图）

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| ★ `pipeline_figure.pptx` | 完整项目流程图（13.33×7.5 in，原生形状，可编辑）：(A) 数据 → (B) 基线与复现 → (C) 评测 → (D) 发现，三行分别是双目 / 单图度量 / 视频；(E) 改进 A 的三步方法和公式；(F) B、C；(G) 应用；顶部图例 | 报告和讲解的主图；改字直接在 PowerPoint 里改 |
| ★ `pipeline_figure.png` / `.pdf` | 上图导出：PNG 4000×2250，PDF 为矢量版（可直接放进 LaTeX） | 报告 Figure 1 |
| `workflow.png` | 旧版 matplotlib 结构图 | 备用 |

生成：`python report/video/pipeline_figure.py`（需要 `results/raw/` 下的深度数据和 `origin/part1a-2a` 分支）；PNG/PDF 用 PowerPoint 打开 pptx 后导出。PPT 第 2 页复用同一个绘图函数，只画 (A)–(D)，按分区逐次单击出现，下方一条横幅概括 Part 3。

### 02_baseline — Slide 3–5 基线实现

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| `1a_stereo/teddy_comparison.png` | Teddy：左右 RGB、真值视差、预测视差、米制深度、无效区域、误差、左右一致性 | **Slide 3 主图** |
| ★ `1a_stereo/stereo_numbers.png` | 数字卡：1.97 px、76.0%、35.7 ms、最好/最差场景 | Slide 3 右侧，或主图下方 |
| `1a_stereo/per_scene_metrics.png` | 15 个场景的误差和有效比例柱状图 | 可选，被问到场景差异时用 |
| `1a_stereo/backup_motorcycle_comparison.png` | Motorcycle 对比图 | 备用 |
| `2a_metric_depth/nyu_0001_typical.png` | NYU #1：RGB、真值、预测、误差（AbsRel 0.094，接近中位数） | **Slide 4 主图** |
| ★ `2a_metric_depth/nyu_numbers.png` | 数字卡：654 张、无尺度对齐、AbsRel 0.111、RMSE 0.393 m、δ1 89.4% | Slide 4 右侧 |
| `2a_metric_depth/backup_*` | 中位数案例 #1102、逐图指标分布 | 备用 |
| `1b2b_video_setup/frames_da2_vs_vda.png` | 几帧 RGB / DA V2 / VDA 对照 | **Slide 5 主图** |
| ★ `1b2b_video_setup/efficiency_table.png` | 效率表：63 ms / 375 MB vs 83 ms / 2.7 GB，注明与官方 `run.py` 逐位相同 | Slide 5 下方或单独一页 |

### 03_results — Slide 6–9 可视化与初步结果

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| ★ `1_side_by_side/sbs_rgb_da2_vda_halfspeed.mp4` | RGB \| DA V2 \| VDA 并排，全部 70 帧，12 fps 慢放（5.8 s），1920×408 | **Slide 6 播放**，正好约 6 秒 |
| ★ `1_side_by_side/sbs_rgb_da2_vda_24fps.mp4` | 同上，原速（2.9 s） | 备用，可循环两遍 |
| ★ `1_side_by_side/sbs_still_frame43.png` | 第 43 帧截图 | 视频播放失败时的替代图 |
| `2_flicker/flicker_qualitative.png` | 上排：第 43 帧光流补偿残差（DA V2 整条轨道亮，VDA 暗）；下排：x–t 放大（DA V2 横条纹） | **Slide 7 主图**；在 PPT 里圈出 DA V2 残差和横条纹 |
| `2_flicker/backup_*` | 全幅 x–t 切片、旧版闪烁曲线 | 备用 |
| ★ `3_drift/m1_drift_slide.png` | 左：间隔 k 帧的尺度变化（1.8% vs 0.5% → 都约 3.6%）；右：尺度轨迹，接缝处标 −5.4% / −5.7% | **Slide 8 主图**，标注已画好 |
| `3_drift/backup_m1_drift_original.png` | 原始三联图 | 备用 |
| ★ `4_hard_cases/hard_cases_3tracks.png` | 一页拼图：双目 PianoL 台灯 + 度量 NYU #88 书店 + 视频细桁架 / 远景压缩 | **Slide 9 主图** |
| `4_hard_cases/stereo_PianoL_lamp.png`、`metric_nyu_0088_bookstore.png`、★ `video_case1_crop.png`、★ `video_case3_crop.png` | 拼图的各个组成部分，分辨率更高 | 想拆成多页时用 |
| `4_hard_cases/video_hard_cases_full.png` | 视频三个困难案例全图 | 备用 |
| `4_hard_cases/backup_*` | Jadeplant 细叶片、NYU #469 镜面 | 备用 |

### 04_future — Slide 10–13 局限与后续改进

Slide 10（局限小结）是纯文字页，不需要图片。

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| `A_flicker/a_d0_frequency.png` | 网格越细能消掉的误差越多：1×1 约 8%，6×10 约 33% | **Slide 11 左图**（诊断） |
| ★ `A_flicker/a_compare_2x2_halfspeed.mp4` | 2×2 视频：RGB / DA V2 / 我们的 A3 / VDA，12 fps，1920×1128 | **Slide 11 最有冲击力的画面**，建议播放 |
| ★ `A_flicker/a_da2_vs_a3_halfspeed.mp4` | DA V2 \| A3 两栏大图，同一归一化 | 只想对比前后时用 |
| ★ `A_flicker/a_compare_still_frame43.png` | 2×2 视频第 43 帧截图 | 视频替代图 |
| ★ `A_flicker/a_results_table.png` | 结果表：相邻帧误差 0.0312 → 0.0207 → 0.0155（VDA 0.0158），边缘 F1、耗时 | Slide 11 右图 |
| `A_flicker/a_xt_slices.png`、★ `a_xt_slices_bottom_row.png` | 五种方法的 x–t 切片；裁剪版只留下排 | 静态替代；**注意 A2/A3 天空里的淡紫色条纹**，讲稿把它当作已知问题说明 |
| ★ `B_drift/causal_shift_s0_s11.png` | 因果检验，只保留 s = 0 和 s = 11 两行：下降跟着接缝移动 | **Slide 12 左图** |
| ★ `B_drift/b_trajectory.png` | 官方拼接 vs B1 vs B2 的尺度轨迹；标注接缝 −5.4% → −0.2%、−5.7% → +2.5%，红框写明新问题 | **Slide 12 主图**（可替换左图） |
| ★ `B_drift/b_results_table.png` | 结果表：接缝变化、最大跳变、间隔 20 帧漂移（红色 = 变差）、耗时 | Slide 12 右图 |
| `B_drift/backup_*` | 4 组完整因果检验、全部变体的漂移图 | 备用 |
| ★ `plan/timeline.png` | 甘特图：A/B 后续、消融、度量线（可选）、Demo，标出 11/17 和 12/11 | **Slide 13 主图** |

## 注意事项

- **改进 A3 的天空颜色**：A3 沿用 DA V2 的归一化，天空被加了偏移，显示为深紫色而不是黑色。这是已知问题 1（偏移被加到整幅图），讲的时候主动提到即可。
- **B1 的数字**：表格和轨迹图用的是 B1-rob（−0.2%）。讲稿 Slide 12 说的“约 0.3%”是三个 B1 变体的大致范围（−0.2% 到 −0.4%），两种说法都对；想统一的话就讲“from 5.4 to about 0.2 percent”。
- **视频分辨率**：并排视频是 1920×408 的横条，放在幻灯片中部，上下留给标题和一句说明；2×2 视频接近 16:9，可以全屏播放。
- **归一化**：所有深度图都是“每种方法整段固定 p2–p98”，改进 A 沿用 DA V2 的参数（`results/figures/part1b_2b_davis/norm_params.json`）；颜色不是共享的米制色标。

### 04_future/C_metric_calibration — 改进 C（队友，`origin/part1a-2a` @ ca17380；PPT 只在第 13 页用虚化 Demo）

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| `blur_demo_nyu_0001.png` | 固定米制背景虚化：RGB、原始/校准深度、两种虚化结果及差异 | **Slide 13 应用预览** |
| `paired_changes.png` | 654 张测试图校准前后的逐图 AbsRel（403 张变好，251 张变差） | 备用，被问到"是否每张都变好"时用 |
| `backup_nyu_0088_calibrated.png`、`backup_nyu_0777_degraded.png` | 书店图校准后仍约 1.65 倍偏远；777 是退化最多的例子 | 备用 |
| `backup_round2_test_changes.png`、`backup_development_scales.png`、`backup_blur_demo_nyu_0517.png` | 第二轮逐图变化、开发集逐图倍率分布、另一张虚化 Demo | 备用 |

同一次更新新增、已复制的其他图：`02_baseline/1a_stereo/stereo_tradeoff.png`（双目误差与覆盖率的取舍，Slide 10 卡片 04 的数字来源），`02_baseline/2a_metric_depth/backup_gpu_scale_and_focal.png`（GPU 重跑的尺度与焦距诊断）。

改进 C 的数字出处：`part3/metric_scale_calibration/ANALYSIS.md`、`part3/round2_calibration_refinement/ANALYSIS.md`、`part2/metric_depth/results/nyu_gpu_resolution_v1/REPORT.md`、`report/audit/README.md`（均在 `origin/part1a-2a`）。
