# GeoAnchor 阶段 2（Mode Z）预设

写定时间：2026-12-09 凌晨，在任何 Mode Z 结果（包括 dev）算出之前。依据：`MODE_Z_TRAINING_PLAN.md`（commit 9682387）。本文与规划冲突时以本文为准；之后的任何修改另起一节，写明原因和时间，并报告改前改后的结果。

## 1. 问题和范围

- **已知是变焦、不知道焦距**：输入被声明为变焦序列（Mode Z）；推理时不给 GT 焦距、GT 变焦比、裁剪参数、深度或位姿。
- Depth Pro 2-H 完全冻结。只改每帧焦距；深度 = exp(x_t) / 逆深度，x_t = log(f_t / W)。
- Mode V 不改；普通输入不调用 Z（ZV8）。

## 2. 数据（冻结）

| 角色 | 内容 | 规模 |
| --- | --- | --- |
| train / val | 纯变焦 S2，从单张图生成：ARKitScenes Training fold 500 个场景（val = visit-id 哈希 < 10%）+ SUN RGB-D 非 NYU 300 张（val = 路径 md5 < 10%）。每张源图 2 条序列；T ∈ {5, 7, 9}；轨迹：恒定 10%，其余 linear-in 30 / smooth-in 20 / zoom-out 20 / cycle 20 / step 10；z_lo ∈ [1, 1.5]，z_hi ∈ [max(1.5, 1.2 z_lo), 3]（log 均匀）；先缩到 960 宽，裁剪后放大回原尺寸，插值随机；轻度 JPEG / 锐化 / 模糊 / 曝光与 z 无关 | `make_zoom_manifest.py --size main`，种子 0 |
| dev | ARKitScenes 开发 17 场景 × 2 帧 → 34 条纯变焦（PZ-A）；SUN RGB-D 从未用过的 40 张（md5 ∈ [100, 160) 且不在 `sun.json`）→ 40 条 PZ-A（只评焦距）；10 条恒定 1.5× 对照（PZ-D）；Bonn 已用的 3 段，每段 10 个 9 帧窗口（步长 3 帧）+ 动态裁剪 → 30 条 PZ-B | 只用于选 TF、标定回退、选最终方法 |
| test | **ARKitScenes Validation 中从未用过的 120 个视频**（种子 0 从 204 个里抽，排除已用 32 个视频和 28 个 visit）× 2 帧 → 240 条 PZ-A + 20 条 PZ-D；**4 段新 Bonn 序列**（见第 6 节修订：moving_nonobstructing_box、synchronous、placing_nonobstructing_box、moving_obstructing_box，与已用场景不同）× 10 窗口 → 40 条 PZ-B（下载完成的部分） | 只跑一次 |

- 评测序列：T = 9，z 在 1 和 2 之间，in / out / cycle / step 四种各占 1/4。
- `make_zoom_manifest.py` 断言 train / val / dev / test 的源场景两两不重叠；训练代码不读 test。
- **SR-RAW**：新的 450 个训练序列只在 Google Drive 上，约 100 GB 量级，截止前无法获取。所以本阶段**没有**真实光学变焦的盲测；已看过的 50 个测试序列如果时间允许，只作为"探索性 / 已见"结果报告，不进入判定。ZV1–ZV3 因此不执行。
- PZ-C（定焦运动、Mode V）不单独生成：V 的行为由 ZV8 回归检查覆盖。

## 3. 方法（冻结）

### 3.1 基线和 oracle

| ID | 焦距 | 逆深度 |
| --- | --- | --- |
| B0 | DP2 视频模式整段共享焦距 | 视频 |
| B1 | DP2 逐帧 FoV | 视频 |
| B2 | DP2 逐帧 FoV | 单图 |
| B3 | GeoAnchor V v2（阶段 1b，整段一个焦距，用其自己的 dev 标定） | 视频 |
| FT2 | 冻结的微调焦距头 v2，逐帧 | 视频 |
| E6 | ZoomAnchor 原规则（最宽帧锚点、残差 > 0.05 删边重解一次、≥ 1.2× 才替换） | 视频 |
| O0 / O1 / O2 / O3 | GT 焦距中位数共享 / 逐帧 GT / 逐帧 GT + 单图逆深度 / 逐帧用 GT 深度拟合的 AbsRel 最优尺度 | — |

Oracle 只作诊断，不参与胜负。

### 3.2 Mode Z

- 绝对候选（每帧，log f/W）：A_dp2、A_ft2、A_struct（该帧视频逆深度上的 StructFocal，f0 = A_dp2）、A_vp（消失点）。缺失的候选用掩码，不当作 0。
- 相对边：所有帧对，E6 的 SIFT / RANSAC 冻结参数；边特征：|log s|、内点数、内点率、残差、旋转、覆盖率、中心偏移、环一致性、与 DP2 / 结构锚点帧间差的分歧。
- **学习模型的输入不含任何绝对视场角线索**（不含任何锚点的绝对 log f/W、图像尺寸、时间序号），只含统计量和相对 DP2 的差。
- 求解：min Σ w_t (x_t − a_t)² + η Σ w_ij (x_j − x_i − l_ij − b_ij)²，`lsq.solve_lsq`。

### 3.3 无训练融合（TF）的选择规则

网格：锚点集 {A1 = dp2, A2 = ft2, A3 = dp2 + struct + vp, A4 = 全部} × TF 级别 {1 均匀, 2 几何置信度, 3 + 配准置信度} × η {0.3, 1, 3, 10, 30} × 鲁棒 {无, Huber 0.02, Huber 0.05}（τ = 1e-3 对角线，λ_geo = 1）。在 dev 上：PZ-D 恒定对照的平均焦距误差不得比 B1 差 0.5 个百分点以上；满足的里面取 PZ-A + PZ-B 平均序列焦距误差最小的；并列时取更简单的。

### 3.4 学习版本

- Z-L1：只学边权（相对 TF 权重的有界 exp 残差，零初始化）；Z-L2：再学候选混合和每帧权重；Z-L3：从 L2 初始化，再学有界偏置 b = log(1.05)·tanh(·)。
- 零初始化时与选定的 TF 完全相同（单元测试）。
- 损失：L_f + 0.5 L_seq + 1.0 L_nh（+ L3：0.2 L_edge + 0.1 L_b）。AdamW lr 3e-4，batch 32 序列，最多 30 epoch，早停 5，种子 0。
- 选 checkpoint：val 上 L_f + 0.5 L_seq + 1.0 L_nh（含初始化本身，即 TF）。
- 时间允许时对最终方法补种子 1、2，报告均值和离散度；不从多个种子里挑测试最好的。

### 3.5 回退和最终方法

- 序列级回退：求解后边残差加权 RMS ≤ τ 才采纳，否则整段用 B1。τ 在 dev 上选：每个 dev 组平均焦距误差不比 B1 差，且比 B1 差 1 个百分点以上的序列 ≤ 10%；满足的里面取 dev 焦距误差最小的。"永不采纳"总是满足。
- 最终方法：TF、L1、L2、L3 各自回退后，取 dev 焦距误差最小的；相差在 0.1 个百分点以内取更简单的。

## 4. 指标

- 焦距：逐序列平均 |f/f_gt − 1|（主），逐帧中位数，带符号均值，δ10 / δ25，帧间增量误差 J_f。
- 深度（有 GT 的 PZ-A ARKitScenes、PZ-B Bonn、PZ-D）：不对齐，ARKitScenes 0.1–8 m、Bonn 0.1–10 m，预测截断到范围；逐帧 AbsRel / δ1 / RMSE，先序列内平均，再序列间平均。
- 时序：T1（s_t = median(gt / pred)：std log s_t、平均 |Δ log s_t|）；纯变焦（PZ-A / PZ-D）上用精确对应点算 J(k)，k = 1, 4, 8。
- 置信区间：按源场景聚类的 bootstrap，10000 次，种子 0，95% 百分位区间。

## 5. 判定（test，最终方法）

| ID | 判定 |
| --- | --- |
| ZV4 | PZ-A（ARKitScenes）AbsRel 相对 B0 下降 ≥ 10%，δ1、RMSE 不退化（3 位小数） |
| ZV5 | PZ-A 的 T1 跳变和 J(1) 不比 B0 差（3 位小数） |
| ZV6 | PZ-A 帧间增量误差 J_f 不比 B1 差 |
| ZV7 | 若最终方法是学习版本：焦距误差相对 TF 再降 ≥ 5%，且 AbsRel / δ1 / RMSE 不比 TF 差；否则不声称学习增益 |
| ZV8 | Mode V 回归：重跑阶段 1b 的 v2 E2 评测，数字与已提交结果相同 |
| ZV9 | PZ-B 全部如实报告；如果失败，适用范围限定为纯变焦 |
| PZ-D | 恒定倍率对照上焦距误差不比 B1 差 0.5 个百分点以上（不产生假轨迹） |

全部基线、oracle、TF 各级、学习各级、回退前后都报告，不挑选。

## 6. 修订记录

- **2026-12-09 01:15（任何结果之前）**：Bonn 测试序列 `static` 的压缩包有 5.8 GB，按服务器到 Bonn 的实测速度（约 0.3 MB/s）需要 5 小时以上，换成同样未用过、场景不同的 `moving_obstructing_box`（320 MB）。只依据文件大小，不依据任何结果。最终 4 段：moving_nonobstructing_box、synchronous、placing_nonobstructing_box、moving_obstructing_box。
