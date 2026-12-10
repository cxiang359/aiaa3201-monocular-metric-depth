# 课程与基线上下文

## 课程评分及材料

- [课程要求摘要](../../SUBMISSION_CHECKLIST.md) 是课程输入和协议的依据。§5.3 要求选择一条改进方向并与未改动方法对照。§6.2 的 NYU 定量评估以 AbsRel 为主，并报 RMSE、δ₁；指定视频只作定性比较。课题额外视频 benchmark 属于补充实证。
- 王老师回复的要点：方法方向开放；相对认可的 SOTA 提升 10% / 5% / 超过但不足 5%，评分上限分别为 100 / 95 / 90。一个指标达到阈值即可，其余指标应同向改善；报告、代码、实验呈现和公平性影响得分。老师未在邮件指定本题的 SOTA 分母或百分比计算细节。随信 EDSR / BasicVSR++ 截图属于 Project 1 的 Vimeo 超分辨率，仅作参考。讲义认可的课程对照和外部评分分母都需明确。
- 工程和历史实验在独立仓库。下列链接固定到本次交接核对的提交。若只有本交接目录访问权，本页足以开始调研；同协议复现时再取对应分支的代码。

## 图片与双目（A 线）

| 方法 | 数据与条件 | 已有结果 |
|---|---|---|
| Part 1A StereoSGBM | Middlebury v3 trainQ，15 对，场景等权 | 视差 MAE 1.9743 px，有效覆盖率 75.98% |
| Part 2A UniDepthV2 ViT-S | NYU 654，CPU FP32，level 0，RGB-only | AbsRel 0.110923，RMSE 0.393103 m，δ₁ 89.4488% |
| Part 3 第一轮，固定倍率 | 同上，在 795 张开发图拟合 | AbsRel 0.103204，RMSE 0.388834 m，δ₁ 89.7799% |
| Part 3 第二轮，仅尺度＋偏移 | 同上，按场景分开发验证 | AbsRel 0.101196，RMSE 0.390030 m，δ₁ 89.8715%，边缘 F1 0.4965 |
| Part 3 第二轮，尺度＋偏移＋引导滤波 | 同上，开发集按 AbsRel 选中的组合 | AbsRel 0.101071，RMSE 0.388172 m，δ₁ 89.8959%，边缘 F1 0.4445 |
| H100 独立设置 | UniDepthV2 ViT-S FP16，level 0 | raw AbsRel 0.110800，开发集尺度校准后 0.103119 |

- 第二轮组合相对本组 CPU 基线 AbsRel 下降 8.88%；原始边缘 F1 0.5002。组合的滤波部分收益很小，边缘退化明显。H100 开发预测的焦距与尺度偏差相关约 0.54，可作为提出校准假设的线索。GPU 与 CPU 的参数和分数各自对应自己的设置。
- 源码和证据：[双目报告](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part1/classical_stereo/results/sgbm_final/REPORT.md) · [NYU 原始评估](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part2/metric_depth/results/nyu_test_vits/REPORT.md) · [第二轮校准](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part3/round2_calibration_refinement/results/round2_v1/REPORT.md) · [GPU 报告](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part2/metric_depth/results/nyu_gpu_resolution_v1/REPORT.md)。

## 视频（B 线）

- Part 1B 用 Depth Anything V2-Small 逐帧，Part 2B 用 Video Depth Anything-Small 离线 FP16。组员运行记录中的上游过山车文件只有 70 帧（24 fps），因此该次运行使用全部 70 帧。复跑记录解码帧数与来源版本。两者均为相对逆深度，视频源无 GT。
- 在组员 11 月 14 日记录的同一套 Farnebäck 对齐、固定整段归一化及共享掩码下，DA V2-S → VDA-S 的相邻帧残差为 0.0284 → 0.0145，平均尺度变化约 1.4% → 0.3%。后续 M1–M5 另有口径，引用数值时使用对应的定义与表。VDA 仍有窗口接缝和长程漂移，平滑过强也会抹掉真实变化。
- 组员截至 12 月 2 日的进展：在额外片段上，部分后处理改善稳定性，有真值子集的 AbsRel 没有提升。FlowFuse 是待验证的候选：用视频低频深度作锚点，保留单图细节，再用光流或跟踪做置信加权。计划中的对比和 SOTA 判断需要按当前论文、代码和实际评测复核。
- 源码和证据：[逐帧基线](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part1/mono_baseline/README.md) · [VDA-S 复现](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part2/video_depth/README.md) · [原始基线观察](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part2/part1b-2b-observations.md) · [12 月 2 日进展](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part3/part3-progress.md) · [FlowFuse 与现有 SOTA 计划](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part3/sota-plan.md)。

## 新文献入口

- 图片：[MoGe 实现及权重](https://github.com/microsoft/MoGe) · [FoundationGeo 原论文，表 2 区分 metric / relative](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/275.pdf#page=11) · [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)。
- 视频：[Video Depth Anything 与官方评测](https://github.com/DepthAnything/Video-Depth-Anything) · [GemDepth](https://arxiv.org/abs/2605.10525) · [ICDepth](https://arxiv.org/abs/2607.01677) · [DVD](https://arxiv.org/abs/2603.12250)。
- 同时覆盖单图和视频：[Depth Pro 2 论文](https://arxiv.org/abs/2611.26603) · [官方代码和权重](https://github.com/apple-aiml-research/ml-depth-pro-2)。作者的单图米制主表未列 NYUv2，作为外部 NYU 强对照需按课程协议自己跑。
