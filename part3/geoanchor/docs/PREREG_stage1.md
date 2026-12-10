# GeoAnchor 阶段 1（最小版，模式 V）预设

写定时间：2026-12-08，**在任何测试集（E2 测试集、NYU）结果算出之前**。设计见 `part3/geofocal-fusion-plan.md`，代码规划见 `CODE_PLAN.md`。本文写定后，下面列出的设置、判定和要报告的组都不再改；如果必须改，另起一节写明原因，并把改前、改后的结果都报告。

## 1. 方法（固定）

- Depth Pro 2-H 完全冻结。只改每段视频（或每张图）的一个焦距 f，深度 = f ÷ (W × 逆深度)。
- 模块：`geoanchor/models.py` 的 `GeoAnchorV`，配置 `configs/min.yaml`（= `base.yaml`）。
  - 每帧 MLP（2 层，宽 128），输出 α、β、c、权重和 log σ；Δ = α·lr_s + β·lr_vp + c，段内加权池化；
  - **零初始化**（`init: dp2`，12/8 定），训练开始时与 Depth Pro 2 逐位相等；
  - 输入：焦距头特征 e_t、StructFocal 投票（宽范围 [f₀/3, 3f₀]）及平面统计、形状误差、消失点投票，均由 DP2 输出或 RGB 离线算出。
- 损失：L_f（smooth-L1，β = log 1.05）+ 0.1·L_nll + 1.0·L_noharm + 1.0·L_over（m = log 1.03）。
- 训练 60 个 epoch，AdamW，lr 1e-3，batch 256，每个 epoch 中 1.0× 样本占 40%，种子 0。按 **val 损失**选 checkpoint。
- 回退：|Δ| > κσ 且 σ < σ_max 才采纳，否则 f = DP2 的焦距本身。κ、σ_max 只在 dev 上按 `calibrate.py` 的规则定（单图、视频分开）：
  - 候选：κ ∈ {0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4}；σ_max ∈ dev 上 σ 的 10/25/50/75/90 分位或 ∞；
  - 约束：dev 1.0× 样本的焦距"变差率"（|err| > |err_DP2| + log 1.01）≤ 2%，且每个 (数据集, 倍数) 组的平均焦距误差都不比 DP2 差；
  - 在满足约束的候选里取 dev 平均焦距误差最小的；没有候选满足时 κ = ∞（永不采纳）。

## 2. 数据（固定）

| 角色 | 内容 | 用途 |
| --- | --- | --- |
| train | ARKitScenes depth-upsampling **Training** fold 中随机 383 个场景（种子 0），去掉 val 后 1029 段；每段 10 帧；先缩到 960×720，再做 z = 1 和 2 个 log 均匀 z ∈ [1, 3] 的中心裁剪；z > 1 时一半"裁剪不缩放"、一半"裁剪后放大"（随机插值，30% 轻微锐化，30% JPEG）。每段另加 6 个随机帧子集（1、1、2、3、5 帧和 T/2 帧）| 梯度 |
| val | 同一批下载里按 visit id 分出约 10% 的场景（117 段） | 选 checkpoint |
| dev | 现有开发集：ARKitScenes 17 段 × {1.0, 1.5, 2}×，TUM 3 段 × 3，ETH3D 3 景 × 3（共 69 段），以及其中每一帧单独作为单图 | 只用来定 κ、σ_max 和常数去偏的 γ̂ |
| test | E2 测试集（`manifest_test.json`：ARKitScenes 15 段 + Bonn 3 段，各 1.0/1.5/2×，共 54 段）；NYU 官方测试集 654 张 × {1.0, 1.5, 2}×（E7 协议） | 只用于最终报告 |

`data/splits.py::assert_no_leak` 在生成 manifest、训练、标定时检查：训练场景必须属于 Training fold，且 video id 和 visit id 都不在 dev / test 中。

## 3. 对比方法（固定）

- **DP2**：Depth Pro 2 自己的焦距（视频模式的整段焦距；NYU 为单图焦距）。
- **R0**：StructFocal + 单侧门控 τ = 1.15（E2 / E7 的 "Ours"，本仓库现有不训练方法）。
- **常数去偏**（检查 3c）：r ≥ 1.15 时 f = f₀·r^(1/γ̂)，γ̂ 在 dev ARKitScenes 1.5× / 2× 段（f_gt/f₀ ≥ 1.3）上取中位数。
- **GT 焦距**：只作参照上限。
- 所有方法共用同一份 DP2 逆深度；指标代码沿用 `e0_struct.depth_metrics`（视频）和 `e7_nyu.course_metrics`（NYU）。
- 回归检查：DP2 和 R0 在 E2 测试集上的逐段数字应与 `results/figures/part3/structfocal/e2/e2_test_summary.json` 一致。

## 4. 判定（E2 测试集；NYU 同样计算，分开报告）

| 编号 | 判定 | 通过条件 |
| --- | --- | --- |
| V1 | 正常画面不变差 | 每个 1.0× 组的 AbsRel、δ1、RMSE（3 位小数）都不比 DP2 差 |
| V2 | 所有组不变差（报告，不作为通过条件） | 每个组都不比 DP2 差 |
| V3 | 相对不训练的方法有提升 | 合并 AbsRel 比 R0 再降 ≥ 10%，且合并 δ1、RMSE 不比 R0 差 |
| V5 | 学习部分不只是常数去偏 | 合并 AbsRel 比常数去偏再降 ≥ 5%，且合并 δ1、RMSE 不比它差 |
| V7 | 不修过头 | 每个放大组（1.5×、2×）的 AbsRel、δ1、RMSE 都不比 R0 差 |
| V4 | 几何输入有用（相对"微调焦距头"） | 合并 AbsRel 低于微调焦距头，且合并 δ1、RMSE 不比它差；另报告每个放大组 |

- 时序（设计 8.4 判定 2）：模式 V 每段只乘一个常数，由结构保证（`tests/test_core.py::test_mode_v_one_focal_per_clip`），本阶段不单独评测。
- **[补充，同日，仍在任何测试结果之前]** 判定 4 改为执行（上表 V4）：`baselines/ft_focal_head.py` 已实现。微调对象是 Depth Pro 2 焦距网络的 FoV 头（ViT-S 主干冻结），训练 / 验证数据、样本构造、1.0× 占比 40% 与 GeoAnchor 完全相同；损失为 L_f + L_over；8 个 epoch，AdamW lr 1e-4，按 val 损失选模型（含"未微调"本身作为候选）；视频的整段焦距按 Depth Pro 2 的规则取前 16 帧 FoV 中位数。预测路径先用未微调的头检查：必须复现 Depth Pro 2 自己的焦距（只差输入缩放后的 uint8 取整）。消融 `no_geo` 仍然报告。
- 判定 8（相对按噪声去偏）不适用：阶段 0b 还没有做。

## 5. 消融（全部报告，不挑选）

`configs/ablations/`：`no_geo`、`no_e`、`no_vp`、`no_shape_err`、`no_over`、`no_noharm`、`init_struct`、`pool_mean`。每个都用同样的训练、选模型、dev 标定流程，在同样的测试集上报告。

## 6. 已知局限（预先写明）

- 训练帧缩到 960 宽，而 E2 测试的 ARKitScenes 1.0× 是 1920 宽，存在分辨率差异；
- 只有 ARKitScenes 一个训练来源（Hypersim、MegaDepth 没有下载），室外泛化未知；
- 模式 Z（变焦序列、可微最小二乘层）只实现了层本身和单元测试，本阶段不训练、不评测。

## 7. 修订（2026-12-08，dev 诊断之后、任何测试集结果之前）

**发生了什么**：按第 1 节训练的 `min_s0` 在 val（训练场景里留出的部分）上很好，但在 dev 上诊断出**记住了训练相机**：
- ARKitScenes dev 上表现很好（视频 1.5× 焦距误差 43% → 3.3%，2× 72% → 3.6%）；
- 换了相机的 ETH3D、TUM 上凭空"修正"：ETH3D 1.0× 真值 Δ ≈ 0，模型给出 Δ = +99%；TUM 1.0× +5%；
- 因此 dev 标定的"每组都不比 DP2 差"约束几乎拒绝所有采纳（视频 dev 31.8% → 31.6%，单图 0% 采纳）。

原因：训练只有 ARKitScenes 一种相机（iPad，视场角固定），网络可以从焦距头特征 e_t 和 log(f₀/W) 等"绝对视场角"线索直接回归出这台相机的焦距，而不去读几何。这正是设计文档第十节"捷径：场景类型 / 训练数据单一"的风险。

**修订**（主方法改为 `configs/geo_only.yaml`，对应设计文档 3.2 节"去偏"的本意）：
- 去掉 e_t（`use_e: false`）和绝对视场角线索 log(f₀/W)、H/W（`drop: [abs]`）；只保留几何证据（结构 / 消失点投票及其相对 f₀ 的分布、平面和形状误差统计、帧间离散度）。
- 其余（数据、损失、训练、选模型、标定规则、测试集、判定 V1–V7）全部不变。
- dev 上的结果（只作为修订依据）：ETH3D 不再凭空修正（±3–5%）；标定后视频 dev 平均焦距误差 31.8% → 4.6%，单图 29.9% → 24.8%，dev 1.0× 变差率 0%。

**报告方式**：`geo_only` 为主方法，判定 V1–V7 对它执行；`min_s0`（原设计）照样在测试集上评测并报告，作为"单一相机训练会学到相机先验"的证据。消融改为以 `geo_only` 为基准（`no_vp`、`no_shape_err`、`no_over`、`no_noharm`、`init_struct`、`pool_mean`）；`no_geo`（只有 e_t 和绝对线索、没有几何）保留为"不用几何的学习"参照。`no_e` 删去（与 `geo_only` 重复）。
