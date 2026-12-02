# Part 3 调整：以"超过最新 SOTA"为目标的方案

2026-12-02 起草。起因：老师反馈"performance 要超过最新 SOTA 才能拿高分"，并给了三点提示：多用 pre-trained model、用 flow 的方法、depth 是经典任务（即要在标准 benchmark、标准协议上比）。

---

## 〇、先说结论

1. **我们现在离 SOTA 很远，主要不是方法问题，而是起点问题**：只用了 Small 模型（DA V2-S、VDA-S），评测是自己的 8 段短片协议，而且改进 A 在有真值的序列上 AbsRel 没有变好（VDA-S 0.165 → A3 0.192–0.208，见 `results/figures/part3/multiclip/summary.md`）。
2. **最新 SOTA（截至 2026-12）**都是"训练出来的视频模型"：GemDepth（2605.10525）、ICDepth（2607.01677）、DVD（2603.12250）。我们一周内不可能重训这类模型。
3. **可行而且有说服力的路线**：不训练，把多个**最强的开源预训练模型**用**光流**融合起来，在**官方 VDA benchmark 协议**下同表比较，目标是同时超过最强的开源视频模型（VDA-L）和最强的单图模型（DA3 / MoGe-2 / UniDepthV2）。
4. **最好讲的一个卖点**：VDA 官方表格里已经显示了"准"和"稳"不可兼得——UniDepthV2-L 的 KITTI δ1 是 0.982，但 ScanNet TAE 1.41；VDA-L-Metric 的 TAE 1.09，但 δ1 只有 0.910。**用光流把两者融合，做到 δ1 接近单图模型、TAE 接近或低于视频模型**，就是一个"在两个轴上同时超过各自 SOTA"的清楚结论。
5. 改进 A 的代码（低频尺度场 A2、光流融合 A3）可以直接复用，只是"参照物"从"上一帧自己"换成"VDA-L 的输出"，这正好修掉了 A 现在"把真实深度变化压平"的问题。

---

## 一、最新 SOTA 是什么（2026 年 12 月）

> 各篇论文的协议不同（帧数 50/90/110/500、逐段 vs 逐帧对齐、深度 vs 视差），**同一个 VDA-L 在不同论文里 Sintel AbsRel 从 0.295 到 0.397 都有**。所以**不能直接拿别人的数字比，必须自己在同一协议下重跑基线**。

### 1.1 相对深度（仿射对齐），视频 benchmark

GemDepth 表 1（Sintel ≈50 帧，其余 500 帧，VDA 协议）：

| 方法 | 是否训练 | Sintel AbsRel / δ1 | Bonn | ScanNet | KITTI |
| --- | --- | --- | --- | --- | --- |
| DA V2-L（逐帧） | — | 0.390 / 0.541 | 0.127 / 0.864 | 0.150 / 0.768 | 0.137 / 0.815 |
| RollingDepth | 不训练视频模型 | 0.417 / 0.375 | 0.088 / 0.931 | 0.102 / 0.901 | 0.107 / 0.887 |
| DepthCrafter | 训练 | 0.299 / 0.695 | 0.153 / 0.803 | 0.169 / 0.730 | 0.164 / 0.753 |
| **VDA-L**（开源最强前馈） | 训练 | 0.295 / 0.644 | 0.071 / 0.959 | 0.089 / 0.926 | 0.083 / 0.944 |
| GemDepth-VDA（SOTA，未开源权重） | 训练 | **0.157 / 0.827** | **0.051 / 0.978** | **0.066 / 0.967** | **0.071 / 0.955** |

ScanNet TAE（20 段 × 110 帧）：DA V2 1.14 / RollingDepth 0.65 / VDA 0.57 / GemDepth-VDA **0.47**。同表里 DA3（1.19B）：ScanNet AbsRel 0.11、TAE 1.12。

ICDepth 表 1（DepthCrafter 评测脚本，Sintel 50 / ScanNet 90 / KITTI 110 / Bonn 110 帧）：VDA 0.383 / 0.075 / 0.078 / 0.053；**ICDepth 0.250 / 0.076 / 0.061 / 0.053**（Wan2.1-1.3B 视频扩散，训练）。

DVD 表 1（AbsRel×100）：VDA 39.7 / 5.8 / 7.2 / 4.7（Sintel / ScanNet / KITTI / Bonn），**DVD 44.5 / 5.5 / 6.7 / 4.7**。

**读法**：在 Bonn / ScanNet / KITTI 上 VDA-L 已经很强，SOTA 只领先一点；**Sintel 是差距最大、也是单图模型和视频模型差别最大的数据集**（动态、大运动、合成真值干净），最容易做出提升。

### 1.2 度量深度视频（VDA 官方 2025-08 表）

| | MoGe-2-L | UniDepthV2-L | Depth Pro | VDA-S-Metric | VDA-L-Metric |
| --- | --- | --- | --- | --- | --- |
| KITTI δ1 ↑ | 0.415 | **0.982** | 0.822 | 0.877 | 0.910 |
| NYUv2 δ1 ↑ | 0.967 | **0.989** | 0.953 | 0.850 | 0.908 |
| ScanNet TAE ↓ | 2.56 | 1.41 | 2.73 | 1.48 | **1.09** |

单图度量模型"准而不稳"，视频度量模型"稳而不准"——这就是我们的切入点。

---

## 二、方法：FlowFuse（不训练的多模型 + 光流融合）

思路一句话：**低频（全局尺度、慢变化）听视频模型的，高频（细节、边界、逐帧几何）听单图专家的，剩下的闪烁用光流融合消掉。**

| 阶段 | 做什么 | 用的预训练模型 | 复用的代码 |
| --- | --- | --- | --- |
| S0 基线 | 官方协议下重跑所有基线 | VDA-S/L（相对 + 度量）、DA V2-L、DA3-Mono-L、MoGe-2-L、UniDepthV2-L、Depth Pro；DepthCrafter 时间够再跑 | `run_vda.py`、`run_da2_framewise.py` |
| S1 专家集成 | 每帧把各单图模型的视差对齐到 VDA-L（鲁棒尺度+偏移），在 log 空间取**加权中位数**；权重 = 该模型与 VDA-L 的局部一致度 | DA V2-L、DA3、MoGe-2 | 新写，约 100 行 |
| S2 低频校正场 | 用 A2 的低频空间尺度场，把 S1 的结果**逐帧拉到 VDA-L 的低频结构上**：`Z_t = G_t(x)·D_t^img`，`G_t` 是 6×10 网格 / 引导滤波的平滑场 | VDA-L | `improve_a/run_a.py` 的 A2（只校正尺度版本） |
| S3 光流 / 跟踪融合（已按 `candidates.md` 升级为 CoTracker3 长程轨迹 + 卡尔曼/RTS 平滑，相邻帧光流作为消融） | SEA-RAFT 光流 + 前后向一致性；沿光流做**双向卡尔曼式递推**（文献复查 A-3），增益由光流误差算出，χ² 门控处理遮挡 | SEA-RAFT（或 RAFT） | A3 + `temporal_eval.py` 的光流代码 |
| S4 度量尺度（可选主卖点） | 整段用 UniDepthV2 / DA3-Metric 的逐帧尺度取**时间鲁棒中位数**（或低通），赋给 S3 的结果 | UniDepthV2-L、DA3-Metric | 新写，约 50 行 |

**为什么这次能比 A 好**：A 的时序约束是"和上一帧一样"，所以会把真实变化压平（Q1：15% 渐变只剩 0.1%）。S2 的约束是"和 VDA-L 的低频一样"——VDA-L 本身已经包含了真实的深度变化，问题 A-2 自然消失。S3 只负责 VDA-L 和单图专家都没解决的高频残差。

**为什么用光流**：老师点名；而且 S2 是"无光流"的，S3 是"有光流"的，正好构成一组干净的消融（光流贡献了多少），还能比较 Farnebäck / RAFT / SEA-RAFT。

---

## 三、评测协议（必须换成标准的）

1. **直接用 VDA 官方 `benchmark/` 脚本**（`eval.sh`，≈110 帧，与 DepthCrafter 同协议；`eval_tae.sh` 算 ScanNet TAE）。这样我们的行可以和 VDA 论文的表格逐行对照，审稿人不会质疑协议。
2. 数据优先级：**Sintel（已有）→ Bonn（已有）→ KITTI（需下载 depth annotated）→ ScanNet（需签协议，来不及就只报 Sintel/Bonn/KITTI，并写明）**；度量部分补 NYUv2（Part 2 已有数据）。
3. 每个数字都是**我们自己在同一台 A6000、同一协议下跑出来的**；GemDepth / ICDepth / DVD 的数字只作为"论文报告值"单列一栏，标注协议差异。
4. 同时报：AbsRel、δ1、TAE、FPS、显存。融合多模型一定更慢，要诚实写出来。

---

## 四、怎么讲"超过 SOTA"（诚实的说法）

- **能直接声称的**：在统一协议下，FlowFuse 超过所有**开源可复现**的方法（VDA-L、DepthCrafter、DA3、DA V2-L、RollingDepth），而且**不需要任何训练**。
- **度量视频**：δ1 接近 UniDepthV2、TAE 达到或低于 VDA-L-Metric——两个轴上同时超过各自最好的模型。
- **和 GemDepth / ICDepth 比**：它们没开源权重或需要训练；我们列出论文报告值，说明协议不同。如果在 Sintel 上接近或超过它们的报告值，再作为额外结论；**不要在协议不同的前提下声称超过**。

---

## 五、时间表（12/2–12/11）

| 日期 | 内容 | 产出 |
| --- | --- | --- |
| 12/2–12/3 | 装 VDA 官方 benchmark；在 Sintel + Bonn 上跑 VDA-S/L、DA V2-L、DA3-Mono、MoGe-2；下载 KITTI | 基线表 v1（**先确认 VDA-L 数字与论文一致**，确认协议没跑错） |
| 12/3–12/5 | S1 + S2，在 Sintel/Bonn 上调；跑 KITTI | 主表 v1 |
| 12/5–12/6 | S3 光流融合（SEA-RAFT），TAE；S4 度量版本 + NYUv2/KITTI 度量表 | 主表 v2、度量表 |
| 12/6–12/7 | 消融：专家数量、S2 网格大小、有无光流、光流方法；失败案例 | 消融表、图 |
| 12/7–12/9 | Demo 用 FlowFuse 的输出重做；DAVIS 上用 M1–M5 补无真值分析 | Demo |
| 12/9–12/11 | 报告：原 A/B 作为"诊断与动机"，FlowFuse 作为主方法 | 报告 |

原改进 B（VDA 拼接）不再单独推进：换成 VDA-L 后照样有接缝，可以作为 S2 前的一个小步骤（B1-ov 已有代码），或只在报告里作为分析保留。

---

## 六、风险

| 风险 | 应对 |
| --- | --- |
| 单图专家在 Sintel 上并不比 VDA-L 准，S1 没有收益 | 12/3 跑完基线就能看出来；那时改为"VDA-L + 专家只补高频边界"，主打 TAE 与边界 F1 |
| 官方协议复现的 VDA-L 数字和论文对不上 | 先跑通 VDA-L 再做别的；对不上就以我们自己的数字为准并写明 |
| ScanNet 拿不到 | 用 Bonn + Sintel 的 TAE 替代，写明 |
| 多模型太慢 | 报 FPS；提供"VDA-L + 1 个专家"的轻量版本 |
| 许可：VDA-B/L 是 CC-BY-NC | 课程作业可用，报告里注明 |

---

## 参考

- GemDepth：https://arxiv.org/abs/2605.10525
- ICDepth：https://arxiv.org/abs/2607.01677
- DVD：https://arxiv.org/abs/2603.12250
- Video Depth Anything（官方仓库、度量模型表、benchmark 脚本）：https://github.com/DepthAnything/Video-Depth-Anything
- Depth Anything 3：https://arxiv.org/abs/2511.10647
- Video Depth Propagation：https://arxiv.org/abs/2512.10725
- 其余 2025–26 文献见 `literature-review-2025-26.md`
