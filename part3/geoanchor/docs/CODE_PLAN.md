# GeoAnchor 代码规划

起草日期：2026-12-08。分支：`GeoAnchor`（从 `part1b-2b` 拉出）。状态：**只有规划，还没有写代码**。

方法设计以 `part3/geofocal-fusion-plan.md`（含 [检查修订] 和 [0a修订]）为准。本文只回答"代码怎么组织、按什么顺序写、每一块怎么验收"。两份文档冲突时，以设计文档为准，并回到本文修改。

**标记约定**：[决定] = 需要组内拍板；[待核] = 需要在服务器上确认；**最小版 / 完整版** 与设计文档第三节一致。

---

## 〇、一页摘要

1. **思路**：Depth Pro 2（DP2）完全冻结。在它的输出之上训练一个小的焦距模块，只改焦距 f，深度 = f ÷ (W × 逆深度)。训练只需要相机内参，不需要深度真值。
2. **代码分四层**，每一层只依赖它下面的层：
   - **L0 数据**：数据源、官方划分、排除清单、裁剪 / 变焦样本构造，输出 manifest；
   - **L1 离线预计算**：DP2 推理（GPU，一次性）、几何特征（CPU，多进程）、帧间边（只用于模式 Z），写入特征库；
   - **L2 模型**：每帧编码器、段内池化（模式 V）、边编码器 + 可微最小二乘层（模式 Z）、回退规则、损失。**纯 PyTorch，不依赖 DP2，只读特征库**；
   - **L3 实验**：训练、开发集上定阈值、端到端推理、基线、评测和预设判定。
3. **DP2 冻结带来的最大好处**：DP2 只跑一次，几何特征只算一次，之后训练和消融都只在特征库上跑小网络，几分钟一轮。
4. **已有代码怎么用**：`structfocal/`、`geoanchor_checks/` 里的脚本是已经预设并报告过的实验，**不改动**，保证可复现。GeoAnchor 通过薄封装层 `geoanchor/geo/` 调用其中的函数；需要改行为的地方（例如平面拟合残差）在封装层里复制一份再改，并写单元测试确认默认参数下与原函数输出一致。
5. **写代码的顺序**：先把"零初始化 = DP2 逐位相等"和"最小二乘层退化成 ZoomAnchor"这两个结构性质用单元测试钉住，再接数据和训练。
6. **对应设计文档的阶段**：阶段 0b（检查 5–8）→ 阶段 0（不训练的图融合，模式 Z）→ 阶段 1 最小版 → 阶段 2 完整版 → 阶段 3 评测和消融。
7. **需要先拍板的三件事**（第十节）：每帧编码器的初始化（设计文档里两处说法冲突）、训练 / 验证 / 开发集的划分、焦距头特征 e_t 能否取到。

---

## 一、目录结构

```
part3/geoanchor/
├── CODE_PLAN.md                  # 本文
├── README.md                     # 使用说明：环境、命令、产物位置（写完代码后补）
├── configs/
│   ├── base.yaml                 # 特征维度、网络宽度、损失权重、优化器
│   ├── min.yaml                  # 阶段 1 最小版（继承 base）
│   ├── full.yaml                 # 阶段 2 完整版
│   ├── ablations/*.yaml          # 每个消融一个文件，只写与 base 不同的项（8.3 节）
│   └── splits.yaml               # 训练 / 验证 / 开发 / 测试的场景清单和排除清单
├── data/                         # L0
│   ├── sources/
│   │   ├── arkit.py              # ARKitScenes 官方训练集：场景、帧、每帧内参
│   │   ├── hypersim.py           # 合成室内，场景子集
│   │   ├── megadepth.py          # 户外，COLMAP 内参 + 过滤
│   │   ├── srraw.py              # 真实光学变焦序列，EXIF 焦距，按序列划分
│   │   └── unlabeled.py          # L_distill 用的无标注视频 / 照片
│   ├── splits.py                 # 读取 splits.yaml；assert_no_leak()
│   ├── zoom.py                   # 裁剪 / 放大和内参换算；裁剪方式随机化（防捷径）
│   ├── samples.py                # 构造 S1 / S2 / S3 / S4 / S5 / S8 样本
│   └── make_manifest.py          # 命令行：生成 manifest（与 e0_dp2_infer 的格式兼容）
├── precompute/                   # L1
│   ├── dp2_infer.py              # GPU：逆深度、f0、焦距头特征 e_t；可分片、可断点续跑
│   ├── geo_features.py           # CPU 多进程：h_t、p_t、n_t、log r_struct
│   ├── vp_features.py            # CPU 多进程：消失点特征 v_t
│   ├── normals.py                # 完整版：q 空间法向图 m_t
│   ├── edges.py                  # 模式 Z：EXIF 焦距比或 SIFT 配准得到边特征 g_ij
│   └── build_store.py            # 把上面的输出合并成特征库，写 index
├── geo/                          # 对已有实验代码的薄封装（不改原文件）
│   ├── struct.py                 # 包装 structfocal.py / e1_planes.py，多返回残差等统计量
│   ├── vanishing.py              # 包装 check4_vanishing.py 的 segments / vanishing_points / frame_votes
│   └── register.py               # 包装 e6_zoomanchor.py 的 features / register
├── geoanchor/                    # L2：纯 PyTorch，只读特征库
│   ├── store.py                  # 特征库读写；FeatureStore、ClipRecord
│   ├── features.py               # 特征拼接、标准化（只在训练集上拟合）、缺失掩码
│   ├── dataset.py                # 按片段取样本；变长片段的 collate（padding + mask）
│   ├── models/
│   │   ├── frame_encoder.py      # E_frame：输出 α、β_vp、c、log w
│   │   ├── shape_encoder.py      # 完整版：m_t 的小 CNN
│   │   ├── pooling.py            # 模式 V：段内加权池化 → 整段 Δ、σ
│   │   ├── edge_encoder.py       # 模式 Z：E_edge 输出 w_ij、b_ij
│   │   ├── lsq.py                # 可微最小二乘层 + 后验方差
│   │   ├── temporal_attn.py      # 完整版：跨帧注意力（可选消融）
│   │   └── geoanchor.py          # 顶层模型：按 mode 组合上面各块
│   ├── fallback.py               # 推理时的回退规则（3.6 节）
│   └── losses.py                 # L_f、L_nll、L_noharm、L_distill、L_seq、L_over
├── baselines/
│   ├── training_free.py          # DP2 闭卷 / 开卷、R0（StructFocal + 门控）、常数去偏、按噪声去偏、仅消失点
│   ├── zoomanchor.py             # E6 原方法（模式 Z 的不训练对照）
│   ├── graph_fusion.py           # 阶段 0：手工权重的最小二乘（复用 lsq.py）
│   ├── focal_unshrink.py         # 包装 e5_unshrink.py
│   ├── ft_focal_head.py          # 方案 1：同样数据微调 DP2 焦距头（GPU，最重要的对照）
│   └── calib_swap.py             # 可选：GeoCalib / AnyCalib 替换焦距
├── train.py                      # 训练入口
├── calibrate.py                  # 在开发集上定 κ、σ_max（单图、视频分开）
├── infer.py                      # 端到端推理：图片 / 视频 → 深度；也可从特征库离线推理
├── eval/
│   ├── run_eval.py               # 精度、焦距、门控、开销（evaluation-plan 第六节）
│   ├── temporal.py               # T1–T6（evaluation-plan 第五节）
│   └── verdicts.py               # 设计文档 8.4 节判定 1–8 自动出结论
└── tests/
    ├── test_lsq.py
    ├── test_identity.py
    ├── test_zoom.py
    ├── test_splits.py
    └── test_geo_wrappers.py
```

阶段 0b 的四个检查仍放在 `part3/geoanchor_checks/`（`check5_synth.py`、`check6_iter_gate.py`、`check7_noise_debias.py`、`check8_vp_anchor.py`），沿用"先写预设、再运行、再写报告"的规则，预设写进新的 `PREREG_0b.md`。

服务器上的产物目录（不进 git）：

```
~/p3_data/geoanchor/
├── manifests/      # make_manifest.py 输出
├── dp2_raw/        # dp2_infer.py 输出，每段一个 npz
├── geo/            # geo_features / vp_features / normals / edges 的中间结果
├── store/          # build_store.py 合并后的特征库 + index.jsonl
├── ckpt/           # 训练权重
└── runs/<run_id>/  # 每次训练 / 评测：配置快照、git commit、日志、指标
```

---

## 二、L0 数据

### 2.1 manifest 格式

沿用 `e0_dp2_infer.py` 已有的格式，只加字段，不改旧字段，所以旧的推理脚本也能读：

```json
{
  "name": "arkit_train_41069021_z1.73_resize-bicubic",
  "dataset": "arkit",
  "split": "train",
  "sample_type": "S1",
  "mode": "V",
  "frames": [
    {"key": "...", "rgb": "arkit/<vid>/wide/<key>.png",
     "K": [fx, fy, cx, cy],
     "zoom": 1.73,
     "crop": [x0, y0, cw, ch],
     "resize": "bicubic",
     "post": {"jpeg_q": 92, "sharpen": 0.0}}
  ]
}
```

- `K` 是**裁剪 / 放大之后**的内参，作为监督：裁剪不缩放时 fx 不变、主点平移；放大回原尺寸时 fx × zoom。
- 主点假设在图像中心（与 StructFocal 一致），所以默认只做中心裁剪；随机偏移裁剪只在消融里打开。
- `mode` 由数据类型决定，**不由配准判断**（设计文档 2.1 节）：S3 和 S2 是 Z，其余是 V。

### 2.2 `zoom.py`

| 函数 | 作用 |
| --- | --- |
| `sample_zoom(rng, p_unit=0.4, lo=1.0, hi=3.0)` | 40% 取 1.0，其余在 [1, 3] 上按 log 均匀取值 [决定] |
| `center_crop_box(W, H, z)` | 中心裁剪框 |
| `apply(img, box, mode, interp, post)` | 裁剪；`mode ∈ {crop, crop_resize}`；放大时随机插值（area / bilinear / bicubic），可选轻微锐化或 JPEG 压缩 |
| `transform_K(K, box, mode, W, H)` | 内参换算 |
| `zoom_path(z_a, z_b, T, kind)` | S2：段内渐变（线性 / 平滑），返回每帧 z_t |

单元测试 `test_zoom.py`：在合成针孔相机上投影已知 3D 点，裁剪 / 放大后用换算出的 K 重投影，像素误差 < 1e-6。

### 2.3 `samples.py`：样本类型

| 类型 | 构造 | 模式 | 用哪些损失 |
| --- | --- | --- | --- |
| S1 固定倍数片段 | ARKitScenes 训练集一段 30 帧（可沿用稀疏抽帧），整段一个 z | V | L_f、L_nll、L_noharm、L_over |
| S2 合成变焦序列 | 单张图逐步裁剪出 5–9 帧，不叠加相机运动 | Z | 上面的加 L_seq |
| S3 真实变焦序列 | SR-RAW 训练部分，每序列约 7 张，EXIF 焦距 | Z | L_f、L_seq、L_over |
| S4 单张图 | Hypersim、MegaDepth，随机倍数 | V（段长 1） | 同 S1 |
| S5 无标注 | 只用 1.0× | V | L_distill |
| S8 覆盖 | 不是单独的数据，而是对 S1 / S4 的**分层抽样**：倍数区间 × 形状误差大小 n_t 各个格子都要有样本 | — | — |

S8 的分层需要先算出 n_t，所以流程是：先按 S1 / S4 生成一个较大的候选池 → 预计算 → `samples.py --rebalance` 按 (倍数, n_t) 分层抽出最终训练集。

S6、S7 已被 [0a修订] 删去，不写。

### 2.4 `splits.py` 和排除清单

- `splits.yaml` 写四个集合：
  - `train`：只来自各数据集的官方训练部分；
  - `val`：从 `train` 的**场景**中再划出约 10%，只用于早停和选 checkpoint；
  - `dev`：现有开发集（ARKitScenes 17 段、TUM、Bonn、ETH3D 开发部分），只用于 `calibrate.py` 定阈值，**不参与梯度**；
  - `test`：E2 / E7 / E9 测试集、SR-RAW 留出约 100 段、NYU、iBims 等，**训练和调参全程不读**。
- 排除清单直接抄设计文档 6.4 节，按"数据集 + 场景 / 序列 id"写死。
- `assert_no_leak(manifest)`：在 `make_manifest.py`、`train.py`、`calibrate.py` 开头都调用；训练集里出现任何排除项就直接报错退出。
- [待核] E0 / E2 用到的 ARKitScenes 视频是否全部属于官方验证集；SR-RAW 是否就是 DP2 表 6 的 ZOOM，用了哪些序列。这两条核完之前，`splits.yaml` 里对应位置标 `TODO` 并让 `assert_no_leak` 拒绝运行。

---

## 三、L1 离线预计算

### 3.1 `dp2_infer.py`（服务器，GPU）

在 `structfocal/e0_dp2_infer.py` 的基础上：

| 改动 | 原因 |
| --- | --- |
| 读取新 manifest 的 `zoom / crop / resize / post` 字段，现场生成输入图 | 不把几万张裁剪图落盘 |
| 用 forward hook 取焦距网络的 CLS token 或池化特征，存为 `e`（float16） | 每帧编码器的输入 e_t；取不到时这个字段为空，模型退化为只用 f0 |
| `--shard i/n` 分片、已存在就跳过 | 5–8 万帧，共享服务器可能中断 |
| 记录每帧耗时和显存 | 评测开销（evaluation-plan 6.5 节） |
| 逆深度按 `target_w = 480` 下采样存储（与 E0 相同） | 几何特征只需要这个分辨率 |

输出：每段一个 `npz`，字段 `inv [T,h,w] f16、f0 [T]、e [T,D] f16、stride、W、H、keys`。

### 3.2 `geo_features.py`（CPU，多进程）

对每帧：

1. 用 f0 和图像中心反投影得到点云（与 `e0_struct.py` 相同）；
2. `geo/struct.py` 中拟合平面、平面对投票（与 R0 设置逐项一致）；
3. 输出：

| 字段 | 维度 | 内容 |
| --- | --- | --- |
| `h` | 64 | 投票在 log(f / f0) 上的核密度，网格 ±log 3（设计文档 3.1 节）；按总权重归一化 |
| `log_r` | 1 | 核密度峰位置 = log(f_struct / f0)；没有有效票时为 NaN |
| `p` | 约 16 | 票数、权重和、fwhm_pct、share_5pct、平面个数、面积占比、f0 下的平面夹角分位数、敏感度分位数 |
| `n` | 约 6 | 平面拟合残差 RMS 的中位数和 90 分位、同一平面对在随机子集下 f 估计的离散度、投票 IQR、有效票数 |
| `scale` | 4 | log(f0 / W)、宽高比、有效深度像素比例、z 是否已知（训练时可用，推理时为 0，只用于诊断，**不输入网络**） |

同时保存**段级**的投票汇总（把整段的票合在一起做一次 `aggregate`），因为模式 V 下 R0 和去偏基线都按段估计。

`n` 需要平面拟合残差，原 `e1_planes.ransac_planes` 不返回。处理办法：在 `geo/struct.py` 里复制一份 `ransac_planes_with_residual`，单元测试确认它在相同随机种子下得到的平面和原函数完全相同。

### 3.3 `vp_features.py`

复用 `check4_vanishing.py` 的 `segments`、`vanishing_points`、`frame_votes`。输出 `v`（约 8 维）：log(f_vp / f0)、票数、有限消失点个数、线段数、单帧估计的离散度、log(f_vp / f_struct)；没有估计时置 0 并给掩码 `v_mask = 0`。

### 3.4 `normals.py`（完整版）

`structfocal.qspace_normals` → 4 × 48 × 64（3 个法向分量 + 有效掩码），float16 存储。

### 3.5 `edges.py`（只用于模式 Z）

- 有逐帧 EXIF 焦距：l_ij = log(f_j / f_i)，标 `source = exif`；
- 没有：`geo/register.py` 中用 E6 的 SIFT + RANSAC 相似变换设置，得到 log s_ij、内点数、内点率、残差、旋转角，标 `source = sift`；
- 帧对：变焦序列取全部帧对。

### 3.6 特征库 `store/`

- 每段一个 `npz`：上面各字段按帧堆叠，加段级字段（`mode`、`sample_type`、`f_gt [T]`、`zoom [T]`、`edges`）；
- `index.jsonl`：每段一行，记录路径、数据集、划分、样本类型、帧数、倍数、是否有 e / v / m；
- `schema_version` 写进每个文件，`store.py` 读取时检查。特征定义改了就升版本，旧库不混用。

---

## 四、L2 模型

### 4.1 数据流

```
FeatureStore ─► dataset.py（按片段取，padding 到 T_max，带 mask）
                   │
                   ▼
         features.py：拼接 [e_t 降维, log(f0/W), h_t, log_r_t, p_t, n_t, v_t, v_mask]
                   │      标准化统计量只在 train 上拟合，存进 checkpoint
                   ▼
         frame_encoder（+ 完整版 shape_encoder(m_t)、temporal_attn）
                   │  每帧输出 α_t、β_t、c_t、log w_t
                   │  Δ_t = α_t·log r_t + β_t·log(f_vp/f0)_t + c_t   （缺失项乘掩码）
                   │  a_t = log f0_t + Δ_t
          ┌────────┴────────┐
     mode V              mode Z
   pooling.py      edge_encoder → w_ij、b_ij；l_ij = log s_ij + b_ij
  整段一个 x、σ       lsq.py：每帧 x_t、σ_t
          └────────┬────────┘
                   ▼
           训练：losses.py          推理：fallback.py → f_t → 深度
```

### 4.2 `frame_encoder.py`

- 最小版：MLP，2–3 层，宽 128，输入约 100 维（不含 e_t 时）。
- e_t 先过一个线性层降到 32 维；e_t 缺失时这一支输出 0。
- 输出头：α、β_vp、c、log w。**初始化方式是待拍板的问题**（第十节第 1 条），代码里做成配置项 `init: dp2 | struct`：
  - `dp2`：α、β、c 的输出层权重和偏置全为 0 → Δ = 0，开始时与 DP2 逐位相等（设计文档第五节的结构保证）；
  - `struct`：α 的偏置为 1，其余为 0 → 开始时等于不去偏的 StructFocal（设计文档 3.2 节的写法）。
- log r_t 为 NaN（没有有效票）时，这一项乘 0，并把"有没有票"作为输入特征之一。

### 4.3 `pooling.py`（模式 V）

模式 V 下整段共享一个 x，等价于没有边、所有帧共用一个未知量的最小二乘：

```
x = Σ_t w_t a_t / Σ_t w_t,      σ² = 1 / Σ_t w_t
```

这样模式 V 和模式 Z 的 σ 含义一致，回退规则可以共用。单张图是 T = 1 的特例。完整版可以把加权平均换成注意力池化（消融）。

### 4.4 `lsq.py`（模式 Z）

- 输入：a [B,T]、w [B,T]、边列表 (i, j) [B,E,2]、l [B,E]、w_e [B,E]、各自的 mask；
- 组装 A = D_w + L_w、b = D_w a + Bᵀ W_e l，`torch.linalg.solve` 批量求解，返回 x 和 σ² = diag(A⁻¹)；
- padding 的帧：对角线置 1、右端置 0、与其他帧无边，不影响真实帧的解；
- 数值保护：w、w_e 用 softplus 加下限 1e-6；某个连通分量所有 w_t 都接近 0 时，A 接近奇异，加 ε·I 并在日志里计数。

单元测试 `test_lsq.py`：

1. 没有边：x = a；
2. 一帧 w → 很大、其他帧 w = 0、所有边等权：结果与 `e6_zoomanchor.solve` 一致（容差 1e-6）；
3. 梯度：`torch.autograd.gradcheck`（float64）；
4. σ² 与对 A 显式求逆的对角线一致。

### 4.5 `edge_encoder.py`

MLP，输入 [log s_ij, 内点数, 内点率, 残差, 旋转角, source 的 one-hot]，输出 w_ij（softplus）和 b_ij（零初始化）。`source = exif` 的边可以选择不过网络、直接给固定大权重 [决定]，作为消融项（设计文档 8.3 节最后一行）。

### 4.6 `fallback.py`

```
adopt = |x − log f0| > κ·σ  且  σ < σ_max
f = exp(x) if adopt else f0          # 不采纳时返回 f0 本身，不经过任何浮点运算
```

- 模式 V 整段只判断一次；κ、σ_max 单图、视频各一套（设计文档 3.6 节第 5 条）；
- 阈值从 `calibrate.py` 的输出文件读取，不在代码里写死。

`test_identity.py`：

1. `init = dp2` 的未训练模型，所有样本的 f 与 f0 逐位相等；
2. 回退时深度图与 DP2 逐位相等（`np.array_equal`）；
3. 模式 V 下，同一段内每帧的 f / f0 相同 → 段内对齐后的时序指标与 DP2 相对差 < 1e-6（evaluation-plan 5.3 节）。

### 4.7 `losses.py`

| 损失 | 实现要点 |
| --- | --- |
| L_f | Huber(x − log f_gt)，δ = log 1.05 [决定] |
| L_nll | (x − log f_gt)² / (2σ²) + log σ；σ 来自 pooling / lsq |
| L_noharm | max(0, \|x − log f_gt\| − \|log f0 − log f_gt\| + δ) |
| L_over | ρ · max(0, x − log f_gt − m)²，ρ > 1，m = log 1.03 |
| L_distill | \|x − log f0\|，只在 S5 上 |
| L_seq | \|(x_j − x_i) − (log f_j^gt − log f_i^gt)\|，只在模式 Z 上 |

每个损失按样本类型掩码，样本没有对应监督时为 0。权重 λ 写在 yaml 里，只在 `val` 上调（`dev` 只用于定 κ、σ_max）。

---

## 五、L3 实验

### 5.1 `train.py`

- `python -m part3.geoanchor.train --cfg configs/min.yaml --run <run_id>`；
- 开始时：`assert_no_leak`、记录 git commit、配置快照、特征库 schema 版本到 `runs/<run_id>/`；
- AdamW，余弦退火；混合模式 V / Z 的 batch 时，按样本类型分组采样，保证每个 batch 都有 1.0× 样本（设计文档第五节：1.0× 占比 ≥ 40%）；
- 每个 epoch 在 `val` 上报：焦距 \|误差\| 中位数（按倍数分组）、"比 DP2 差"的比例、修过头比例；按"val 焦距误差，且 1.0× 变差率不上升"选 checkpoint；
- 最小版在 CPU 上就能训，规模估计几十分钟；完整版（含 m_t 的 CNN）放服务器 GPU。

### 5.2 `calibrate.py`

在 `dev` 上扫描 κ、σ_max，目标：正常画面（1.0×）变差率 ≤ 预设值（例如 2%）[决定] 的前提下，放大画面的焦距误差最小。单图、视频分开；输出 `calib.json`，供 `infer.py`、`run_eval.py` 读取。**扫描结果写进 `PREREG` 之后才能跑测试集。**

### 5.3 `infer.py`

两种用法：

- **端到端**：输入图片 / 视频文件 + 可选 `--mode Z --exif-focals ...`，内部调用 DP2 → 几何特征 → 模型 → 回退 → 深度；用于 Demo 和开销测量；
- **离线**：输入特征库 + checkpoint，只输出每段的 f；用于评测和消融（快）。

### 5.4 `baselines/`

| 基线 | 文件 | 说明 |
| --- | --- | --- |
| DP2 闭卷 / 开卷 | `training_free.py` | 开卷 = 真值焦距 |
| R0：StructFocal + 门控 τ = 1.15 | `training_free.py` | 与 E2 / E3v 设置一致，结果应与已有数字逐位一致（回归测试） |
| 常数去偏（检查 3c） | `training_free.py` | γ̂ 在 `dev` 上拟合 |
| 按噪声去偏（检查 7，阶段 0b） | `training_free.py` | 只有检查 7 通过才加入 |
| 仅消失点 | `training_free.py` | f = f_vp，否则 f0 |
| ZoomAnchor（E6） | `zoomanchor.py` | 模式 Z 的不训练对照 |
| 阶段 0 图融合 | `graph_fusion.py` | 手工 w_t（票数、峰宽）、w_ij（内点数），复用 `lsq.py` |
| FocalUnshrink | `focal_unshrink.py` | 包装 `e5_unshrink.py` 的三种设定 |
| **方案 1：微调焦距头** | `ft_focal_head.py` | 只解冻 DP2 的焦距网络，用**同一份 manifest**（同样的裁剪增强）、同样的 L_f + L_over 训练；直接读图，不读几何特征。这是"几何输入有没有用"的对照，必须与 GeoAnchor 用相同的训练集和 epoch 预算 |
| GeoCalib / AnyCalib | `calib_swap.py` | 可选 |

所有基线输出统一格式：每段一行 `{clip, method, f [T], adopted}`，交给 `run_eval.py`。

### 5.5 `eval/`

- `run_eval.py`：读取各方法输出的 f 和 `dp2_raw` 的逆深度，算深度。指标沿用已有实现（不重写）：
  - 视频片段：`e0_struct.depth_metrics`；
  - NYU：`e7_nyu.course_metrics`（课程协议）；
  - 焦距：\|误差\| 中位数、δ25、δ50（与 DP2 表 6 对照）；
  - 门控行为：采纳数、变好 / 变差数（evaluation-plan 6.4 节）；
  - 开销：每帧耗时、显存（来自 `dp2_infer.py` 和 `infer.py` 的日志）。
- `temporal.py`：T1–T6。T4 复用 `part2/video_depth/temporal_eval.py`。
- `verdicts.py`：读取以上结果，按设计文档 8.4 节判定 1–8 逐条输出"通过 / 不通过 / 不适用"和用到的数字，写成 Markdown 报告。判定规则直接写成代码，避免看完结果再改口径。

---

## 六、与已有代码的关系

| 已有代码 | GeoAnchor 怎么用 | 是否改原文件 |
| --- | --- | --- |
| `structfocal/structfocal.py`（`qspace_normals`、`aggregate`） | `geo/struct.py` 直接导入 | 否 |
| `structfocal/e1_planes.py` | 导入；带残差的平面拟合在 `geo/struct.py` 里复制一份 | 否 |
| `structfocal/e0_struct.py`（`struct_focal`、`depth_metrics`、`gt_depth`） | 导入 | 否 |
| `structfocal/e0_dp2_infer.py` | `precompute/dp2_infer.py` 以它为模板扩展；manifest 格式兼容 | 否 |
| `structfocal/e6_zoomanchor.py`（`register`、`solve`） | `geo/register.py` 导入；`solve` 作为 `test_lsq.py` 的参照 | 否 |
| `structfocal/e5_unshrink.py`、`e7_nyu.py` | 基线和 NYU 评测导入 | 否 |
| `geoanchor_checks/check4_vanishing.py` | `geo/vanishing.py` 导入 | 否 |
| `geoanchor_checks/check3c_debias.py`（`fit_gamma`） | 常数去偏基线导入 | 否 |
| `part2/video_depth/temporal_eval.py` | T4 导入 | 否 |

导入方式：这些脚本目前用 `sys.path.insert` 互相导入，不是包。`geo/` 里统一用一个 `_legacy.py` 把 `part3/structfocal`、`part3/geoanchor_checks` 加进 `sys.path`，其他模块只从 `geo/` 导入，不直接碰旧路径。

`test_geo_wrappers.py`：在 E0 已有的 2–3 段开发数据上，封装层的 f_struct、f_vp 与旧脚本保存的 JSON 结果逐项一致。

---

## 七、实施顺序和验收

| 步 | 内容 | 对应设计阶段 | 验收 | 在哪跑 | 估计用时 |
| --- | --- | --- | --- | --- | --- |
| 1 | 目录骨架、`configs/`、`store.py`、`lsq.py`、`fallback.py`、`pooling.py`，以及 `test_lsq`、`test_identity` | — | 单元测试全过（用随机构造的特征） | 本地 | 半天 |
| 2 | `geo/` 封装层 + `test_geo_wrappers` | — | 与旧结果逐项一致 | 本地 | 半天 |
| 3 | 阶段 0b 检查 5–8（`geoanchor_checks/`，先写 `PREREG_0b.md`） | 0b | 每项写报告；结论决定 `n_t`、`v_t` 的用法和按噪声去偏基线是否存在 | 本地 + 服务器 CPU | 1.5–2 天 |
| 4 | 阶段 0 图融合（`graph_fusion.py`），只在 SR-RAW 模式 Z 上 | 0 | 写预设后跑开发部分 | 本地 | 半天 |
| 5 | L0：`sources/`、`splits.py`、`zoom.py`、`samples.py`、`make_manifest.py` + `test_zoom`、`test_splits` | 1 | `assert_no_leak` 通过；随机抽 20 个样本人工看裁剪图和 K | 本地 | 1 天 |
| 6 | 下载训练数据（ARKitScenes 训练集子集、Hypersim 子集、MegaDepth、SR-RAW） | 1 | 数据量与 6.5 节估计一致 | 服务器 | 1–2 天（瓶颈） |
| 7 | L1：`dp2_infer.py`、`geo_features.py`、`vp_features.py`、`edges.py`、`build_store.py` | 1 | 先在开发集上跑，R0 的 f_struct 与已有 E2 结果一致；再跑训练集 | 服务器 GPU + CPU | 0.5 天写 + 2–7 GPU 小时 + 约 2.5 小时 CPU |
| 8 | 最小版 `frame_encoder`、`edge_encoder`、`losses.py`、`dataset.py`、`train.py`、`calibrate.py` | 1 | val 上 1.0× 变差率不高于 DP2；2× 焦距误差低于常数去偏 | 本地 / 服务器 | 1 天 + 几小时训练 |
| 9 | `baselines/`（含 `ft_focal_head.py`）+ `eval/` | 3 | R0 复现已有 E2 / E7 数字 | 服务器 | 1–1.5 天 |
| 10 | 完整版：`normals.py`、`shape_encoder.py`、`temporal_attn.py`、e_t | 2 | 相对最小版在 val 上的增量 | 服务器 GPU | 2–3 天 |
| 11 | 测试集评测 + `verdicts.py` + 消融（`configs/ablations/`） | 3 | 8.4 节判定 1–8 的报告 | 服务器 | 2–3 天 |

步 1、2、5 不依赖数据下载，可以和步 6 并行。课程截止（12/11）前只做到步 1–3 的一部分；其余是课程之后的论文版本（与设计文档 11.2 节一致）。

---

## 八、可复现和实验记录

- 每次训练 / 评测一个 `run_id`，目录下保存：配置快照、git commit（工作区不干净时拒绝跑测试集）、特征库 schema 版本、`calib.json`、日志、指标 JSON；
- 随机种子：数据构造、平面 RANSAC、训练各一个，写进配置；
- 测试集评测之前，预设（阈值、判定规则、要报的组）写进 `part3/structfocal-plan.md` 新的一节并提交，之后才运行；
- 结果表和精选图放 `results/figures/part3/geoanchor/`，大文件留在服务器。

---

## 九、风险对应的代码措施

| 风险（设计文档第十节） | 代码里的措施 |
| --- | --- |
| 训练 / 测试泄漏 | `assert_no_leak` 在三个入口调用；排除清单写死在 `splits.yaml` |
| 模糊 / 上采样捷径 | `zoom.py` 随机裁剪方式、插值、后处理；消融配置 `crop_only.yaml` |
| 修过头 | `L_over`；`verdicts.py` 判定 7 按倍数分组检查 |
| 单图误采纳 | 单图、视频两套 κ、σ_max；`calibrate.py` 分开扫描 |
| 学习部分不显著 | 常数去偏、按噪声去偏、`ft_focal_head` 与 GeoAnchor 由同一个 `run_eval.py` 评测；`verdicts.py` 判定 4、5、8 自动出结论 |
| 焦距头特征取不到 | `e` 字段可为空，`frame_encoder` 自动去掉这一支；消融 `no_e.yaml` 本来就要做 |
| 共享服务器中断 | 推理和特征计算都可分片、断点续跑 |
| 时序不变被实现错误破坏 | `test_identity.py` 第 3 条；`temporal.py` 对模式 V 的方法自动检查"相对差 < 1e-6" |

---

## 十、需要先拍板的事

| # | 问题 | 选项 | 建议 |
| --- | --- | --- | --- |
| 1 | **[已定 12/8：默认 `dp2` 零初始化，`struct` 作为消融]** **每帧编码器怎么初始化**。设计文档 3.2 节写"α 初始化为 1，开始时等于不去偏的 StructFocal"，同一节和第五节又写"零初始化，开始时 Δ = 0，与 DP2 相同"，两者冲突 | `dp2`（Δ = 0）/ `struct`（α = 1） | 默认 `dp2`：第五节"训练开始时输出与 DP2 相同"是安全设计的一部分，而 E7 已经说明不去偏的 StructFocal 在正常单图上会变差。`struct` 作为消融 |
| 2 | **划分**：`val` 从训练场景里划，`dev` 只用来定阈值，这样开发集不参与梯度 | 照此 / 开发集也参与早停 | 照此。开发集已经被 0a、0b 的检查反复看过，再拿来早停会让阈值偏乐观 |
| 3 | **e_t**：服务器上的 DP2 代码能否取出焦距网络的中间特征 | — | 步 7 之前先在服务器上确认 [待核]；取不到就最小版不用 e_t |
| 4 | `source = exif` 的边是否直接给固定大权重 | 固定 / 学习 | 学习为主，固定作为消融 |
| 5 | 正常画面变差率的上限 | 1% / 2% / 5% | 2%（与设计文档 3.6 节一致） |
| 6 | 损失里的 Huber δ、ρ、m | — | δ = log 1.05、ρ = 4、m = log 1.03，只在 `val` 上调 |
