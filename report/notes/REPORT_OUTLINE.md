# 最终报告详细大纲（CVPR 格式，6–8 页）

整理于 2026-12-10。依据：课程 Project 3 PDF、老师 2026-12-07 回信、四个分支（`part1a-2a`、`part1b-2b`、`part3-research-log`、`GeoAnchor`）的结果文件。截止：2026-12-11 23:59（Canvas）。

本文给出每一节要写什么、放哪些图表、数字是多少、出处在哪里、谁来写。表里的数字都从仓库结果文件里读出，标 **[待补]** 的是还没有的数字，**[待核]** 的是要再确认的地方。

---

## 〇、定位和主线

### 0.1 一句话主线

> 基础模型已经能恢复场景形状，单目度量深度的主要误差是**整体尺度**；尺度可以拆成**焦距 f** 和**逆深度偏差 k** 两部分。我们提出 **CoScale**：一个不训练的**单图**度量尺度校准方法，用另外两个预训练模型提供的焦距线索和深度线索，估计 Depth Pro 2-H+ 每张图的整体尺度；证据不可靠或互相矛盾时退回原模型。

### 0.2 定位的几条约定（全文保持一致）

| 约定 | 内容 |
| --- | --- |
| Part 3 只有一个改进 | **CoScale**，对应课程 Direction B（Metric Scale Calibration）的扩展：从"开发集上一个全局倍率"扩展到"逐图、由跨模型证据估计的倍率" |
| 方法是单图方法 | 每张图独立处理，不使用相邻帧。**不声称时序提升**；逐帧用于视频时的尺度跳变写进局限 |
| 主对照 | Depth Pro 2-H+（官方 H 权重 + 官方焦距估计器），**单图模式**，同一批实测分数做分母 |
| 主方法 | **冻结的 E12d = CoScale**。E5（CoScale-S）是核心模块，只在消融里出现，不在看过 test 后改成主方法 |
| GeoAnchor | 不作为第二个改进；在实验节作为一段**分析**（"只修焦距够不够"），完整内容放附录 |
| 代码中的名字不改 | 冻结配置和评分表里的 `E5_adaptive`、`E12d` 等键保持原样；报告附录和 README 放对照表（第十节） |

### 0.3 对照课程 PDF 的必做项

| 课程要求 | 报告中的位置 | 状态 |
| --- | --- | --- |
| 摘要末尾放公开 GitHub 链接 | Abstract 最后一句 | 待写；要定最终入口（见第九节） |
| Related Work 至少引用阅读清单 [1]–[10] | 第 2 节 | 队友 `part3/REFERENCES.md` 已有全部 10 篇 |
| 方法：用自己的话讲清技术路线，配流程图和示例 | 第 4 节，图 4 | 待画图 |
| 实验：定量表、定性图、消融、**分类的**失败案例 | 第 5 节 | 数字齐；图待做 |
| 结论：发现、局限、具体的未来方向 | 第 6 节 | 待写 |
| 双目：MAE（px）和有效预测比例，写明无效规则 | 第 3.1 节，表 1 | ✅ 有数 |
| Part 1 逐帧单目标为 relative depth，诊断闪烁 | 第 3.2 节 | ✅ |
| Part 2 度量模型在 NYU 654 张上，课程协议，不对齐 | 第 3.3 节，表 1 | ✅ |
| Part 2 视频：DA V2-S 对 VDA-S，同帧、同色板、整段固定归一化 | 第 3.2 节，图 2 | ✅（70 帧，要写明） |
| Part 3 和未改动的方法比较 | 第 5 节，表 2 | ✅ |
| 效率：每图/帧耗时、峰值显存、硬件、模型、精度、输入尺寸 | 表 1、表 2 右侧列 | **CoScale 在 NYU 上的耗时 [待补]** |
| RGB、预测深度、应用输出、**三个困难案例**（来自给定数据） | 图 5、图 6 | ✅ 素材已有 |
| 引用所有数据集、模型、外部代码 | 参考文献 | 待合并 bib |
| `depth_results.zip`：rollercoaster 并排视频 + 一个应用 | 不在正文；报告里引用 | ✅ 已打包并推送（等推送确认） |

### 0.4 对照老师 12/07 回信

| 老师的要求 | 我们的回应 |
| --- | --- |
| 在**完整评测集**上、公平一致的协议下提升 | NYU 654 张全量，同批 H+ 做分母，同掩码同截断 |
| 更多、更多样的数据集 | KITTI、ETH3D、DIODE、Sintel（全量 + 独立留出） |
| 不伤害正常条件 | 如实报告：E12d 在 NYU 上 290/649 张退化；DIODE 室内、Sintel 留出 δ₁ 下降（局限节） |
| 评估时序一致性 | 声明是单图方法；局限节给出逐帧使用时的尺度曲线和 Sintel 诊断，不声称提升 |
| 助教会复跑代码、做统一评测 | 公开仓库的 `REPRODUCE.md`、冻结配置和缓存校验 |
| 对齐高质量论文的写法 | 预先冻结方法、配对消融、bootstrap 区间、失败案例 |

评分口径（老师早先说明）：超过 SOTA ≥ 10% 最高 100，≥ 5% 最高 95，> 0 最高 90；一个指标达标即可，但其他指标不能下降。NYU 上 AbsRel −12.14%，δ₁ +3.25 pp，RMSE −6.99%，三项同向。

---

## 一、标题、摘要

### 标题（备选）

1. **CoScale: Training-Free Cross-Model Consensus for Monocular Metric Scale Calibration**
2. Where Does Metric Depth Go Wrong? Diagnosing and Calibrating Scale in Monocular Depth Foundation Models

定稿前在 arXiv / Google Scholar 查一下 "CoScale" 是否已被用过。备选名：ConScale、TriScale。

### 摘要要点（约 180–220 词，英文）

1. 背景：单目度量深度基础模型结构好，但绝对距离仍会整体偏远或偏近。
2. 我们先在课程基线上确认：双目的米制尺度完全来自标定；逐帧相对深度会闪烁；UniDepthV2-S 在 NYU 上只乘一个开发集倍率 AbsRel 就降 7%。
3. 诊断：尺度误差 = 焦距误差 × 逆深度偏差。
4. 方法：CoScale，冻结三个公开模型，用 MetricAnything Student 的焦距比和 MoGe-2 的深度比，可信度加权、向 1 收缩、冲突回退；再处理无效像素。
5. 结果：NYU 654 张课程协议下，相对 Depth Pro 2-H+ AbsRel −12.1%、δ₁ +3.3 pp、RMSE −7.0%；KITTI −25.3%，ETH3D −21.0%。
6. 局限：独立 Sintel 场景只 −2.3% 且 δ₁ 下降；逐帧用于视频时有尺度跳变。
7. 最后一句：`Code: https://github.com/cxiang359/aiaa3201-monocular-metric-depth`（[待定] 是否指向某个分支）。

---

## 二、篇幅分配（8 页正文）

| 节 | 页数 | 主要图表 | 负责人 |
| --- | --- | --- | --- |
| 1 Introduction | 0.75 | 图 1（teaser） | 共同 |
| 2 Related Work | 0.6 | — | 共同 |
| 3 Baselines and Diagnosis（Part 1/2） | 1.6 | 表 1、图 2、图 3 | 双目/NYU：队友；视频/诊断：你 |
| 4 Method: CoScale | 1.3 | 图 4（流程图） | 队友主写，你写 4.1 |
| 5 Experiments | 2.9 | 表 2–5、图 5–7 | 队友：5.1–5.4、5.7；你：5.5、5.6 |
| 6 Limitations and Conclusion | 0.5 | — | 共同 |
| References | 不计页数 | — | 共同 |
| Supplementary / Appendix | 不计页数 | 表 A1–A4 | 你：GeoAnchor、时序；队友：开发轮次 |

如果超页，优先压缩：2 Related Work → 3.1 双目细节 → 5.5 GeoAnchor 分析（缩成一段 + 一张小表）。

---

## 1 Introduction（0.75 页）

**段落结构**

1. **问题**：度量深度对机器人、AR、测距等应用重要；DPT、Depth Anything 系列解决了相对深度；UniDepth、Depth Pro、UniDepthV2、Depth Pro 2 等直接输出米数，但"闭卷"（模型自己估计相机）时绝对距离仍会整体错。
2. **观察**：课程基线里，结构基本正确，错的是整体尺度。证据：UniDepthV2-S 在 NYU 上一个开发集倍率就降 7%；NYU 逐图 |log 尺度误差| 与 AbsRel 相关 0.845。
3. **思路**：误差来源可以写成 f 和 k 两个因子；不同预训练模型在不同图上犯的尺度错误不同，它们的焦距和深度可以互相作为证据。
4. **贡献（三条）**：
   - 一个从课程基线出发的**尺度误差诊断**（双目 → 相对深度 → 度量深度，f × k 分解，真值焦距与最优倍率的上限）；
   - **CoScale**：冻结、免训练、带回退的跨模型尺度校准，单图输入；
   - 在 NYU 课程协议和 4 个外部数据集上的**预先冻结评测**，附配对消融、分类失败案例，以及"只修焦距是否足够"的分析。

**图 1（teaser）**：同一张 NYU 图（建议 `001136`，尺度 0.771，AbsRel 0.368 → 0.056）：RGB / DP2-H+ 深度 / CoScale 深度 / 两者误差图，共用 0–10 m 色标和 0–2 m 误差色标。出处：队友 `part3/demo/`。

---

## 2 Related Work（0.6 页）

| 小节 | 必引（课程清单） | 补充引用 |
| --- | --- | --- |
| 双目几何 | [1] SGM；[2] KITTI | Middlebury（Scharstein 等） |
| 单目相对深度基础模型 | [3] DPT；[4] Depth Anything；[5] Depth Anything V2 | MiDaS |
| 度量深度 | [6] UniDepth；[7] Depth Pro；[8] UniDepthV2 | **Depth Pro 2**（主对照）、**MoGe-2**、**MetricAnything**、UniK3D |
| 视频深度与运动 | [9] RAFT；[10] Video Depth Anything | — |
| 相机内参与尺度 | — | MegaSaM（视频焦距中位数）、Zoom In Scale Out（数码变焦被误当成靠近）、GeoCalib、InFlux（变焦视频内参基准） |
| 测试时融合与校准 | — | 多模型集成、测试时适应（IntriAdapt 等，[待核] 原文） |
| 数据集 | — | NYU Depth V2 [12]、Sintel、KITTI Depth（Uhrig 等）、ETH3D、DIODE；附录用到的 ARKitScenes、Bonn、InFlux、SR-RAW |

写法要点：每一类最后一句说明"和我们的关系"：我们不训练，不改网络，只在输出层面估计尺度；和集成方法不同，我们只估一个整体倍率，并且有回退。

出处：队友 `part3/REFERENCES.md`（课程清单 + 模型和数据集已齐）；你这边 `part3/research-index.md` 第三节（内参相关工作）。

---

## 3 Baselines and Diagnosis（Part 1 / Part 2，1.6 页）

### 3.1 双目：视差到米制深度（队友）

- 方法：OpenCV StereoSGBM，Middlebury v3 的 15 对 quarter-resolution trainingQ；depth = f·B / (d + doffs) / 1000，OpenCV 视差先除以 16。
- 无效规则：OpenCV 无效哨兵、搜索范围外、非正或非有限分母都排除，记为 NaN；`doffs > 0` 时零视差仍可能有效。
- 结果（场景等权）：**视差 MAE 1.9743 px，有效预测比例 75.98%**，CPU 单线程左匹配 35.66 ms/对。MAE 只在有效预测与有效真值的交集上算，覆盖率分母是所有有限正真值像素。
- 观察：左侧有一条由视差搜索范围造成的无效带（Jadeplant 约占图宽 24.3%，Vintage 26.6%）；uniqueness 从 0 到 15，MAE 2.36 → 1.81 px，覆盖率 78.9% → 74.2%（精度和覆盖率的取舍）。
- **和主线的联系**：双目的米制尺度完全由标定的 f 和 B 决定 → 引出"单目缺的就是尺度"。
- 困难案例（放附录或图 6 的一栏）：PianoL（左右光照差异）、Jadeplant（细枝叶和遮挡边界）、Pipes（重复结构与深度不连续）。
- 出处：`part1a-2a` 分支 `part1/classical_stereo/README.md`、`ANALYSIS.md`、`results/sgbm_final/`。

### 3.2 逐帧相对深度与视频深度（你）

- 设置：Depth Anything V2-Small 逐帧；Video Depth Anything-Small offline，默认 FP16，`--encoder vits --max_len 100 --max_res 640`，输入 518（网络张量 518×924）；同一批 70 帧（**片段只有 70 帧，全部使用**，原速 24 fps，640×360）；两者都标为 relative depth；同一色板，每个方法整段固定归一化（2%–98% 分位）。官方 `run.py` 的输出与我们的脚本逐位相同。
- 结果：

| | DA V2-S（逐帧） | VDA-S（视频） |
| --- | --- | --- |
| 相邻帧整体尺度变化 | 1.80%/帧，最大 6.03% | 0.48%/帧 |
| 相邻帧光流补偿误差 | 0.0315 | 0.0161 |
| k = 20 帧尺度变化 | 3.61% | 3.60%（长程优势消失） |
| 关键现象 | 每帧拟合一组全局 (s, b) 只能消掉约 10% 残差 → 闪烁在空间上不均匀 | 尺度下降集中在窗口接缝：24–31 帧 −5.4%，46–53 帧 −5.7% |

- 尺子可靠性：同一套光流对齐 RGB 原图，残差只剩 7.5%（M4）。
- 效率（RTX A6000，torch 2.1.1 + CUDA 12.1）：DA V2-S 端到端 63.4 ms/帧、峰值 375 MB（FP32）；VDA-S 83.3 ms/帧（整段吞吐）、峰值 2689 MB（FP16）。
- 困难案例（视频）：第 31 帧细桁架和轨枕、第 10 帧列车与乘客、第 67 帧远处内容进入画面。
- **和主线的联系**：逐帧独立估计尺度会闪烁；VDA 在窗口内共享尺度所以稳定 → 后文局限节里 CoScale 逐帧使用时的尺度跳变是同一现象。
- 图 2：rollercoaster 第 43 帧三栏（RGB / DA V2-S / VDA-S）+ 逐帧尺度曲线（标出接缝区）。出处：`report/video/03_results/1_side_by_side/sbs_still_frame43.png`、`results/figures/part1b_2b_davis/flicker_analysis.png`。
- 出处：`part1b-2b` 分支 `part2/video_depth/README.md`、`part2/part1b-2b-observations.md`、`results/figures/part1b_2b_davis/`。

### 3.3 单图度量深度：UniDepthV2-S on NYU（队友）

- 设置：`lpiccinelli/unidepth-v2-vits14`，RGB-only，编码器输入 434×574，不传内参，不做对齐；课程协议（480×640，裁剪 [45:471, 41:601]，0.001–10 m，654 张逐图等权）。
- 结果：**AbsRel 0.110923，RMSE 0.393103 m，δ₁ 89.4488%**。CPU 8 线程 FP32 1119 ms/张；H100 FP16 11.33 ms/张，峰值 allocated 453.8 MiB。
- 困难案例：88 bookstore（预测/真值中位比 1.699，整体严重高估）、469 study（反光）、517 bedroom（书堆、椅子边界）。
- 出处：`part1a-2a` 分支 `part2/metric_depth/README.md`、`ANALYSIS.md`、`report/audit/EFFICIENCY.md`。

### 3.4 诊断：误差主要是整体尺度（你 + 队友）

1. **一个倍率就有效**：只用 NYU 795 张开发图拟合全局倍率 s = 0.9699 → test AbsRel 0.1109 → 0.1032（−6.96%）；尺度 + 偏移 → 0.1012（−8.88%）。但开发集逐图最优倍率的四分位范围是 0.915–1.023，跨过 1 → **需要逐图估计**。
2. **尺度误差与 AbsRel 强相关**：NYU 逐图 |log 尺度误差| 与 AbsRel 相关 0.845（出处：`part3/feasibility/nyu_scale_decomposition.py`，用的是 UniDepthV2-S 的逐图元数据）。
3. **f × k 分解**：Depth Pro 类模型的深度 = f ÷ (W × 逆深度)，所以尺度误差 = 焦距误差 × 逆深度整体偏差 k。
4. **上限**（只做诊断，用了真值）：
   - Oracle-f：Sintel 开发 124 张，H+ AbsRel 3.7656 → 2.8016（序列等权）；
   - Bonn：DP2 用真值焦距 0.298 → 0.102（出处：`part3/focal-gap.md`）。
- 图 3：NYU 散点图（横轴 |log 尺度误差|，纵轴 AbsRel）+ 开发集逐图倍率直方图。出处：`part1a-2a` 的 `development_scales.png`；散点图 [待画]。

---

## 4 Method: CoScale（1.3 页，队友主写）

### 4.1 问题设定和误差模型（你）

- 输入一张 RGB；三个冻结的公开模型：Depth Pro 2-H+（主模型，深度 D_H 和焦距 f_H）、MetricAnything Student-PointMap（深度 D_S 和焦距 f_S）、MoGe-2-L（深度 D_M）。
- 输出原图坐标下相机光轴 Z 深度（米）。
- 关键关系：H+ 的深度与它使用的焦距成正比，焦距从 f 换成 f′ 时深度乘 f′/f。
- 推理只用当前 RGB；不用 EXIF、真值内参、相邻帧、文件名。

### 4.2 Consensus Scale（CS，原 E5_adaptive）——核心模块

| 步骤 | 内容（frozen_config.json 的值） |
| --- | --- |
| 焦距线索 | s_f = f_S / f_H（两者换算到同一原图像素坐标） |
| 深度线索 | 在两个模型都有效、为正、并且局部平滑（相邻像素 \|Δlog D\| ≤ 0.2）的像素上，s_d = exp(median(log D_M − log D_H)) |
| 深度线索的可信度 | 覆盖率 ≥ 0.25；MAD ≤ 0.25；4×4 网格中位数的离散度 ≤ 0.30 |
| 范围 | 两条线索都要在 [0.5, 2] 内 |
| 权重 | w_f = 0.5；w_d = 0.5 × 覆盖率 / (1 + MAD + 网格 MAD) |
| 向 1 收缩 | s = exp( Σ wᵢ log sᵢ / (0.35 + Σ wᵢ) )，0.35 是"不修正"的虚拟权重 |
| 回退 | 没有可信线索，或 \|log(s_f / s_d)\| > 0.5（两条线索相差约 1.65 倍以上）→ s = 1 |
| 输出 | D = s · D_H |

设计理由（报告里要写）：
- 两条线索分别对应 f 和 k（呼应 4.1 和 5.5）；
- 只在证据一致时修，并且修正幅度往 1 收缩，避免修过头；
- 4×4 网格一致性要求"整张图各区域给出的倍率一致"，这正是"整体尺度错"的定义。

### 4.3 Validity Selection（VS，原 E6）

- 动机：Sintel 开发时发现 H+ 有像素输出正无穷，而真值有限；乘倍率修不了。
- 规则：比较校准后 H+ 与 Student 的无效像素数（掩码外、非有限、≤ 0）；只有 Student **严格更少**时才整图换成 Student，相等保留 H+。

### 4.4 Cross-model Hole Filling（HF，E12d 相对 E6 的新增部分）

- H+ 为主时用 Student 的有效像素补洞；Student 为主时用**原始** H+ 补；两边都无效保留原值，交给统一评分规则。

### 4.5 实现细节

- 权重版本：H `68426c7`、focal `622659d`；MoGe `42acd8f`；Student `616a5e6`（见 `frozen_config.json`）。
- 精度：H+ BF16，MoGe 和 Student FP16；resolution_level 9。
- 三个模型的预测按 RGB 哈希 + 配置哈希缓存，融合和评分可以在 CPU 上复跑。
- 规则在 Sintel 124 张开发图上确定后冻结，之后所有 test 只跑一次。

**图 4（流程图）**：RGB → 三个模型 → 两条线索（f 比、深度比）→ 可信度检查 / 加权收缩 / 冲突回退 → s·D_H → 有效性选择 → 补洞 → 输出。用颜色区分"核心模块 CS"和"无效像素处理 VS + HF"。

---

## 5 Experiments（2.9 页）

### 5.0 协议（放在本节开头，约 1 段）

- **NYU（课程协议，主评测）**：官方 testNdxs 654 张，填充深度，预测恢复到 480×640，裁剪 [45:471, 41:601]，0.001–10 m，预测截断到该范围，逐图计算后等权平均，不做尺度对齐。
- 外部数据集（每个只和同批 H+ 比，不合成总分）：

| 数据集 | 场景 | 真值 | 规模 | 深度范围 | 聚合 |
| --- | --- | --- | --- | --- | --- |
| KITTI selected validation | 室外驾驶 | 激光雷达，稀疏 | 1000 | 0.001–80 m | 逐图 |
| ETH3D 高分辨率（公开训练划分，13 场景） | 室内外混合 | 激光扫描，高分辨率单反原图 | 454 | 0.001–100 m | 场景等权 |
| DIODE validation | 室内 325 + 室外 446 | 激光扫描，稠密 | 771 | 0.001–350 m | 逐图 |
| Sintel Final（全量 23 序列，含 300 张独立留出） | 合成 CG 动画 | 渲染深度 | 1064 | 0.001–1000 m | 序列等权 |

- 所有方法同掩码、同截断；无效预测按统一规则夹到上下限。
- 披露：开发过程接触过 NYU 开发图和示例；ETH3D 是公开训练划分，不是隐藏测试；基础模型训练数据可能与这些基准重叠，无法逐样本排除。

### 5.1 主结果：NYU（表 2）

| 方法 | AbsRel ↓ | δ₁ ↑ | RMSE (m) ↓ | 备注 |
| --- | --- | --- | --- | --- |
| UniDepthV2-S（Part 2） | 0.1109 | 89.45% | 0.393 | 课程基线 |
| + 全局倍率（开发集拟合） | 0.1032 | 89.78% | 0.389 | Part 3 起点 |
| + 尺度 + 偏移 + 引导滤波 | 0.1011 | 89.90% | 0.388 | 边缘 F1 0.4965 → 0.4445（负结果） |
| **Depth Pro 2-H+**（主对照） | 0.1152 | 89.82% | 0.495 | — |
| MoGe-2-L | 0.0976 | 92.64% | 0.371 | 辅助模型 |
| MA-Student | 0.1036 | 91.83% | 0.391 | 辅助模型 |
| CoScale-S（仅 CS） | 0.1015 | 93.03% | 0.466 | 核心模块 |
| **CoScale**（冻结，E12d） | **0.1012（−12.14%）** | **93.07%（+3.25 pp）** | **0.460（−6.99%）** | 主方法 |
| CoScale+LR（E12c_fixed，次要候选） | 0.0947 | 93.17% | 0.401 | 附录 |

- 表右侧加效率列：输入尺寸、每图耗时、峰值显存。**[待补] NYU 上三个模型的实测耗时和显存**（第五轮只有 KITTI/ETH3D/DIODE 的数：KITTI 上 H+ 中位 0.062 s、保留 6.55 GiB；MoGe 和 Student 各 0.055 s、3.12 GiB；RTX 4090 48 GB）。融合本身的 CPU 耗时 [待补]。
- 文字要点：
  1. 相对主对照三项同向改善，跨过 10% 档；
  2. **大部分收益来自 CS**（−11.86%），VS 只切换 5 张，HF 在 NYU 上一个像素都没改；
  3. **必须正面写 MoGe-2-L 在 NYU 上三项都更好**，然后引出 5.2：MoGe 在 KITTI 上 AbsRel 0.217、DIODE δ₁ 51%，不稳；
  4. 逐图看：290/649 张（H+ 无无效像素的图）退化，最差 000089 +0.110（放进失败案例）。
- 出处：`part3-research-log` 分支 `part3/results/round4/nyu/summary.csv`、`ROUND4.md`。

### 5.2 跨数据集泛化（表 3）

AbsRel / δ₁ / RMSE，每个数据集只和自己的 H+ 比：

| 方法 | KITTI | ETH3D（场景等权） | DIODE | Sintel 独立留出 300（序列等权） |
| --- | --- | --- | --- | --- |
| DP2-H+ | 0.1158 / 88.56 / 3.207 | 0.1143 / 88.00 / 0.886 | 0.9622 / 69.22 / 15.60 | 0.8074 / 37.85 / 152.97 |
| MoGe-2-L | 0.2174 / 42.32 / 4.557 | 0.1052 / 90.93 / 1.001 | 0.9701 / 51.06 / 16.83 | 0.7636 / 30.56 / 155.27 |
| MA-Student | 0.0887 / 94.22 / 2.744 | 0.1080 / 91.38 / 0.949 | 1.0198 / 64.30 / 17.04 | 0.7448 / 28.88 / 148.18 |
| CoScale-S | 0.0865 / 95.61 / 2.808 | **0.0888 / 93.68** / 0.749 | 0.9476 / 66.30 / 15.48 | 0.7785 / **38.89** / 153.04 |
| **CoScale** | **0.0865 / 95.61** / 2.806 | 0.0903 / 93.15 / **0.746** | **0.8918** / 66.14 / **14.78** | 0.7887 / 36.06 / **146.60** |
| CoScale 相对 H+ | −25.3% / +7.06 pp / −12.5% | −21.0% / +5.15 pp / −15.8% | −7.3% / **−3.08 pp** / −5.2% | −2.3% / **−1.79 pp** / −4.2% |

另报 Sintel 全量 1064 张：H+ 3.1924 / 38.87% / 87.40 m → CoScale 1.0856 / 42.68% / 78.18 m（−66.0%），但去掉 Bandage 场景族后只降 15.6%；640 张来自开发场景，不能算独立。

文字要点：
1. 真实相机数据（NYU、KITTI、ETH3D）上三项同向，降幅 12–25%；
2. **CoScale 在 ETH3D 上三项都好于三个单模型**；MoGe 在 KITTI 上崩溃、Student 在 DIODE/Sintel 上 δ₁ 低 → "直接换一个模型"不是通用解；
3. DIODE 室内（325 张）δ₁ 79.15% → 68.16%（−11.0 pp），而室外三项都改善；Sintel 留出只在 Cave 改善，Alley、Temple 退化；
4. CoScale-S 在 ETH3D、Sintel 留出上比完整 CoScale 更好 → 无效像素处理的泛化不稳（呼应 5.3）。
- 出处：`part3/external/results/main_metrics.csv`、`ROUND5.md`、`part3/results/round4/main_scopes.csv`。

### 5.3 消融（表 4）

**表 4a：逐步加模块（配对差值，后者减前者）**

| 数据 | H+ → CS | CS → VS | VS → HF |
| --- | --- | --- | --- |
| NYU 654 | AbsRel −0.0137；δ₁ +3.21 pp；RMSE −0.029 m | 只切换 5 张；AbsRel −0.0003 | 654 张完全不变 |
| Sintel 留出 300 | AbsRel −0.0289；δ₁ +1.05 pp；RMSE +0.07 m | 切换 94 张（27 胜 67 负）；AbsRel +0.0112；δ₁ −2.84 pp | AbsRel −0.0010 |
| Sintel 全量 | AbsRel −0.250；δ₁ +4.84 pp | 切换 186 张（70 胜 116 负），但均值 AbsRel −1.83（被少数大胜拉动） | AbsRel −0.031 |
| KITTI | E5 已到 0.0865 | — | 相对 CS 只多降约 0.025% |

出处：`part3/results/round4/paired_ablation.csv`、`part3/external/results/paired_ablation.csv`。

**表 4b：线索和融合方式（只在 Sintel 开发 124 张上测过，要注明）**

| 方法 | 说明 | 结果（序列等权） |
| --- | --- | --- |
| Oracle-f（E1） | 真值焦距 | AbsRel 3.7656 → 2.8016 |
| Oracle-s（E2） | 逐图事后最优倍率 | 相对 Student 序列等权降 65.8%，逐图等权只降 1.1% |
| Cue-f（E3）/ Cue-d（E4） | 只用一条线索 | [待核] 从 `history/single_image/REPORT.md` 取数 |
| Fuse-Mean / Fuse-Fixed（E5 两个对照） | 简单平均 / 固定权重 | 简单平均 2.2354；逐图等权从 Student 1.2234 退化到 3.0216 |
| CoScale-S（E5 自适应） | — | 3.3857；δ₁ 39.01% → 45.59% |

注意：Cue-f / Cue-d 在 NYU 上没有单独评测。若补测，只需要 CPU 读缓存，但要标为冻结后的事后分析。

**表 4c（可选，或放附录）：放弃的局部修复路线**：LR（E8）、LR-Only（E9）、CS+LR（E10）、LR-Nbr/Agree/Both（E11）、按折选参数（E12a–c）、CoScale+LR（E12c_fixed）。结论：复杂规则没有稳定胜出，冻结最简单的 E12d。

### 5.4 效率（可并入表 2）

| 组件 | 硬件 / 精度 | 每图耗时（中位） | 峰值显存 |
| --- | --- | --- | --- |
| DP2-H+ | RTX 4090 48 GB，BF16 | KITTI 0.062 s；DIODE 0.099 s；ETH3D 16.7 s（高分辨率原图） | 6.55 / 7.19 / 45.86 GiB（PyTorch reserved） |
| MoGe-2-L | FP16 | 0.055–0.175 s | 3.1–4.7 GiB |
| MA-Student | FP16 | 0.055–0.175 s | 3.1–4.7 GiB |
| 融合（CS + VS + HF） | CPU | [待补] | — |
| NYU 上整条流程 | — | [待补] | [待补] |

文字：CoScale 的代价是三次前向；ETH3D 上耗时由 H+ 主导。不同硬件的数字不能和 Part 1/2 的 A6000、H100 数字直接排名。

### 5.5 分析：只修焦距够不够？（你，约 0.4 页）

用一个问题开头："CoScale 为什么要同时用焦距线索和深度线索？"然后用 GeoAnchor 的完整 test 回答（数据和方法细节放附录 A）。

| 证据 | 数字 | 说明 |
| --- | --- | --- |
| 焦距是 DP2 的主要失败源之一 | ARKit 数码放大 1.5× / 2×：用帧间几何修焦距后 AbsRel −42.2% / −48.0%（区间不跨 0） | 放大时 DP2 系统性低估焦距 |
| 视频模式无法跟随变焦 | InFlux-Real 变焦视频：焦距误差 35.0% → 9.8% | 整段共用一个焦距 |
| **但只修焦距不够** | ARKit 合成变焦：换成真值焦距 AbsRel 只从 0.309 降到 0.295；恒定 1.5× 对照组从 0.228 **升到** 0.350；InFlux++ 自然场景真值焦距 1.265，DP2 0.799 | 逆深度偏差 k 原本与焦距误差相互抵消 |

结论句：**修好 f 不等于修好深度；CoScale 的深度比线索正是在估 k**，这也解释了 Cue-f 单独使用不够。

出处：`GeoAnchor` 分支 `part3/geoanchor/RESULTS_stage3.md`、`results/figures/part3/geoanchor/unified/final3_test.json`。

### 5.6 定性结果和应用（图 5）

- 图 5a：NYU 三个案例（队友已选，按 AbsRel 改善排序的最大 / 中位 / 最小）：

| 图 | 困难点 | 倍率 | AbsRel H+ → CoScale |
| --- | --- | --- | --- |
| 001136 | 暗房间、低纹理墙面 | 0.771 | 0.3682 → 0.0557 |
| 001401 | 书桌和椅子边界 | 0.994 | 0.1185 → 0.1169 |
| 000089 | 书架边界 | 1.106 | 0.3256 → 0.4352（变差） |

  每个案例：RGB / H+ 深度 / CoScale 深度 / 两张误差图（0–10 m 深度色标，0–2 m 误差色标）。**[待核]** 队友的 6 位 ID 与 Part 2 的 MATLAB ID 是否同一编号方式（Part 2 用的是 88、469、517）。
- 图 5b：**应用**：NYU 001136 背景虚化，2.75 m 起虚化、0.5 m 过渡、高斯半径 10 px，H+ 与 CoScale 用同一参数（`depth_results.zip/2_application/application_blur.png`）。说明视觉变化不等于距离更准。

### 5.7 失败案例分类（图 6 + 一段文字）

课程要求"categorized failure cases"。建议按原因分类，每类一张小图：

| 类别 | 例子 | 原因 |
| --- | --- | --- |
| A. 局部结构错误，整体倍率修不了 | NYU 000089（书架边界，变差）、517（书堆、椅子） | 倍率只改变整体距离，不改变局部排序和边界 |
| B. 修正方向错 | NYU 777 类：原本略偏近，再缩小就更差；290/649 张退化 | 线索本身有误差；向 1 收缩只能减轻 |
| C. 整图切换选错模型 | DIODE `00022_00195_outdoor_170_050`：AbsRel 0.182 → 0.448，δ₁ 98.6% → 0.4%；ETH3D `playground/DSC_0594`：0.162 → 0.338 | "无效像素更少"不代表整图更准 |
| D. 域外场景 | Sintel 留出 Alley/Temple、DIODE 室内 δ₁ −11 pp | 合成渲染与远景；室内激光真值与 NYU 不同 |
| E. 逐帧用于视频时的尺度跳变 | rollercoaster 第 33–69 帧倍率在 1.0 和约 1.45 之间跳 14 次（>20%） | 回退门控在阈值附近来回触发 |

出处：`part3/external/results/case_index.csv`、`part3/results/round4/worst_examples.csv`、`rollercoaster_completion_20261208/branch_timeline.csv`。

---

## 6 Limitations and Conclusion（0.5 页）

**局限（如实写）**
1. 收益主要来自尺度校准；整图切换和补洞在独立场景上不稳定。
2. 独立 Sintel 只降 2.3% 且 δ₁ 下降；DIODE 室内 δ₁ −11 pp。
3. 平均变好不等于每张图变好（NYU 290/649 张退化）。
4. 三次前向，开销约为主模型的 2–3 倍（[待补] 准确数字）。
5. **单图方法，不保证时序一致性**：rollercoaster 上逐帧倍率跳变；Sintel 6 段的时序诊断对统计口径敏感（序列等权 −48.8%，帧对等权 +0.8%），且没有和 DP2 视频模式按论文协议比较。
6. NYU 在开发中被接触过；基础模型训练数据可能与基准重叠。

**未来方向（具体）**
1. 视频：整段视频估一个尺度（中位数或时间平滑），消除逐帧跳变；GeoAnchor 的"整段一个焦距"是初步验证。
2. 更保守的单一门槛，减少 DIODE 室内类的 δ₁ 回退（队友第五轮已提出，但未预注册执行）。
3. 用更多相机和场景学习何时信任哪条线索。

**结论**：一段话总结 f × k 诊断、CoScale 的效果和边界。

---

## 七、附录 / 补充材料

| 附录 | 内容 | 负责人 | 出处 |
| --- | --- | --- | --- |
| A. GeoAnchor（焦距锚定）完整版 | S/V/Z 三档设计、单侧门控、配准 LSQ、最宽帧锚点；stage 1 / 1b（学习模块学到相机先验）/ 2（Mode Z，SR-RAW 光学变焦失败）/ 3（U1–U8 判定，含 U2、U3、U5 未通过） | 你 | `part3/geoanchor/*.md` |
| B. CoScale 开发过程 | 视频关键帧路线被放弃（DynamicReplica H+ δ₁ 99.95%）；第 1–3 轮；局部修复路线 | 队友 | `part3/RESEARCH_LOG.md`、`history/` |
| C. 时序诊断 | Sintel 6 段 jitter 表和敏感性；rollercoaster 倍率曲线 | 你 | `part3/e12d/temporal_holdout/` |
| D. 早期探索 | 改进 A（DA V2 闪烁后处理）、改进 B（VDA 重新拼接）：稳定性提高但准确度不变；候选 C1–C9 与光流膨胀率反例 | 你 | `part3/part3-progress.md`、`candidates.md` |
| E. 预注册与偏差记录 | 冻结协议、InFlux 下载限流等偏差 | 共同 | 各 `PROTOCOL.md`、`PREREG_*.md` |
| F. 方法名对照表 | 见第十节 | 共同 | 本文 |

---

## 八、图表清单

| 编号 | 内容 | 素材状态 |
| --- | --- | --- |
| 图 1 | Teaser：NYU 001136 RGB / H+ / CoScale / 误差 | 有素材（队友），需排版 |
| 图 2 | rollercoaster 第 43 帧三栏 + 逐帧尺度曲线 | 有（你） |
| 图 3 | NYU 尺度误差散点 + 开发集倍率直方图 | 直方图有；散点 [待画] |
| 图 4 | CoScale 流程图 | [待画] |
| 图 5 | NYU 三案例 + 背景虚化应用 | 有（队友） |
| 图 6 | 失败案例分类小图 | 案例 ID 有，图 [待画]（队友说密集缓存不在工作区，需从原盘恢复或用 `plot_case.py` 重画） |
| 图 7（可选） | rollercoaster 逐帧倍率曲线 | 数据有，[待画] |
| 表 1 | Part 1/2 基线：双目、DA V2-S、VDA-S、UniDepthV2-S，含效率 | 数字齐 |
| 表 2 | NYU 主表（含效率列） | 效率 [待补] |
| 表 3 | 跨数据集 | 数字齐 |
| 表 4 | 消融 | 4a 齐；4b 部分 [待核] |
| 表 5 | 只修焦距够不够（GeoAnchor 精简） | 数字齐 |

统一要求：深度色标在同一对比内固定；误差图用同一色标；视频不逐帧归一化；图注写清数据集、帧号/ID、色标范围。

---

## 九、提交前要确认的事

1. **GitHub 入口**：摘要链接指向哪里？建议把各分支的最终内容合进 `main`，或在 `main` 的 README 里放各部分入口。助教会从这里复跑。
2. **命名统一**：报告用 CoScale 体系，仓库保留原名；README 加对照表。
3. **主对照的配置**：确认 E12d 的 "H+" 与 GeoAnchor 用的 DP2-H 加焦距网络是否同一配置（附录 A 要说明）。
4. **[待补] 数字**：NYU 上三模型和融合的耗时/显存；Cue-f / Cue-d 的开发集数字。
5. **ID 编号**：NYU 案例 ID 在 Part 2（MATLAB 1 起）和 Part 3（6 位）之间是否一致。
6. **rollercoaster 帧数**：全文统一写"片段共 70 帧，全部使用"。
7. **推送**：`part3-research-log` 上合并版 zip 的提交（9053a86）待推送；`GeoAnchor` 领先远端 3 个提交；`part1b-2b` 领先 3 个提交。
8. **参考文献**：合并 `part2/metric_depth/REFERENCES.bib`（`part1a-2a`）和 `part3/REFERENCES.md`；补上 Depth Pro 2、MoGe-2、MetricAnything、Sintel、DIODE、ETH3D、KITTI Depth、DynamicReplica、ARKitScenes、Bonn、InFlux、SR-RAW、MegaSaM 等。

---

## 十、方法名对照表（报告 ↔ 仓库）

| 报告中的名字 | 仓库原名 | 角色 |
| --- | --- | --- |
| DP2-H+ | E0_H+ | 主对照 |
| MoGe-2 | E0_MoGe | 辅助模型 / 对照 |
| MA-Student | E0_Student_PointMap | 辅助模型 / 对照 |
| Oracle-f | E1 | 真值焦距上限（诊断） |
| Oracle-s | E2 | 逐图最优倍率上限（诊断） |
| Cue-f | E3 | 只用焦距比 |
| Cue-d | E4 | 只用深度比 |
| Fuse-Mean | E5_simple_mean | 简单平均 |
| Fuse-Fixed | E5_fixed_weight | 固定权重 |
| **CoScale-S**（CS） | E5_adaptive | 核心模块 |
| CoScale-SV（CS + VS） | E6_select | 消融 |
| **CoScale**（CS + VS + HF） | **E12d** | **主方法（冻结）** |
| CoScale-HF₁ | E12e | 只在 Student 分支补洞 |
| Student+Fill | X_student_primary | 简单对照 |
| Fill-Only | E7 | 只补洞 |
| LR / LR-Only / CS+LR | E8 / E9 / E10 | 局部修复路线（放弃） |
| LR-Nbr / LR-Agree / LR-Both | E11_neighbor / consensus / both | 局部修复变体（放弃） |
| CS+LR (fold-a/b/c) | E12a / E12b / E12c | 按折选参数 |
| CoScale+LR | E12c_fixed | 次要候选 |
