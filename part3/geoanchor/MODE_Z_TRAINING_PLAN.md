# GeoAnchor Mode Z — 训练、融合与独立评测规划

> 日期：2026-12-09  
> 状态：待执行研究计划（不是已完成实验，也不是已冻结的预注册）  
> 基于 GeoAnchor 分支 commit 63ed89c66be7d2fcd5e4d395fa02573243f8820c  
> 范围：Mode Z；Mode V 保持原有实现，不改变默认推理行为。  
> 本文承接原方案 2 + 3 融合、Check 2/2b、Stage 1/1b，以及动态变焦研究路线讨论。正式跑实验前需把最终配置、场景清单和判定规则冻结到 PREREG_stage2.md。

## 0. Executive Summary

### 0.1 当前问题与证据

Depth Pro 2 将焦距预测与规范化逆深度分离。以仓库当前采用的参数化为准，米制深度为：

$$
\hat Z_t(p)=\frac{f_t}{W_t\hat d_t(p)}.
$$

因此在固定逆深度输出和图像宽度时，修改焦距相当于对该帧深度乘一个正比例系数。真实变焦过程中，焦距随时间变化；整段共享焦距的模型无法表达这种变化。焦距校准只解决其中一个误差来源，不能保证逆深度本身正确。

当前进展：

| 方法 | 已有证据 | 限制 |
|---|---|---|
| StructFocal / R0 | E2 固定裁剪，AbsRel 0.316 → 0.165 | 整段同焦距，不恢复动态轨迹 |
| GeoAnchor V v2 | E2 AbsRel 0.167，NYU 单图全部回退 | 未超过 R0；单图保持安全不等于校准成功 |
| Fine-tuned FoV Head v2 | E2 AbsRel 0.148 | NYU 1.0× 从 0.115 退化至 0.151 |
| ZoomAnchor E6 | SR-RAW 长焦焦距中位绝对相对误差 18.7% → 3.3% | 短焦 2.1% → 4.5%，中焦 4.8% → 7.1%；没有深度真值 |
| Mode Z | EdgeEncoder、可微 LSQ 层已实现并有单元测试 | 尚未完成训练数据、端到端训练和评测 |

E2 和 NYU 在 Stage 1b 中已二次使用，不再视为未见测试集；evaluation-plan 还记录了 Bonn 开发/测试重叠风险，最终按底层场景重新核验。E6 官方 50 序列也已看过，不作为最终盲测。

最初的 GeoAnchor 是 StructFocal（绝对先验）+ ZoomAnchor（相对边）+ differentiable LSQ 的统一框架。后来 Check 2 发现普通手持视频产生 1.11–1.25× 假变焦，KITTI 行车约 2.30×；Check 2b 的深度分层补偿未通过，单边误差中位数从 0.014 增至 0.032。因而将固定焦距和动态焦距分成 V/Z 两模式是有实验依据的设计决策，不应重新把自动识别变焦设成训练前置条件。

### 0.2 本阶段核心目标

**Stage 2 — Geometry-guided Absolute–Relative Focal Fusion for Known Zoom Sequences**

给定已知属于变焦的 RGB 序列，但不知道有效焦距及实际变焦比例，冻结 Depth Pro 2 深度网络，学习：

1. 每帧绝对焦距证据中哪一种可靠；
2. 哪条跨帧配准边可信；
3. 配准倍率应否进行有限修正；
4. 怎样通过全局图优化恢复每帧焦距，兼顾精度和时序。

核心原则：先做 Oracle；先证明 training-free soft fusion，再证明学习的额外价值；正常视频继续走 V；结果不足时不强行选择学习版本。

### 0.3 执行流程

| Phase | 工作 | 产出 | 优先级 |
|---|---|---|---|
| 0 | 动态变焦 Oracle 诊断、坐标和缓存核查 | Pilot 报告 | P0 |
| 1 | 场景划分、S2 数据生成 | manifest、数据审计 | P0 |
| 2 | DP2 / geometry / registration 离线缓存 | feature store | P0 |
| 3 | 无训练软融合与鲁棒 LSQ | TF baseline | P0 |
| 4 | 分阶段训练 Z-L1/L2/L3 | checkpoints、val curves、消融 | P1 |
| 5 | Dev 标定与安全回退 | calib_z.json | P1 |
| 6 | SR-RAW 与 PZ 独立评测 | JSON、表格、置信区间 | P0 |
| 7 | 失败分析、复现与论文整合 | RESULTS_stage2.md | P0 |

## 1. Research Scope：先把问题定义清楚

**Known Zoom, Unknown Focal Length** 指已知输入属于变焦序列（由用户、采集方式或仅含变焦状态的元数据指定），但推理时不给 GT 焦距、GT 变焦比、GT 深度、真实位姿或裁剪参数。

| 输入 | 模式 | 研究定位 |
|---|---|---|
| 普通定焦视频、单图、固定放大画面 | V | 冻结现有行为 |
| 静止相机的动态中心裁剪 | Z | 核心受控训练与测试 |
| 同一场景、近似固定光心的光学变焦照片序列 | Z | 真实域核心评测 |
| 已知变焦且相机移动、物体运动 | Z | 压力测试，不承诺成功 |
| 未知是否变焦的一般视频 | V 默认 | 自动检测留待未来 |
| 每帧准确有效像素焦距已知 | 直接代入 DP2 | Oracle，不需要重新估计 |

知道正在变焦并不意味着能分离相机平移引起的图像放大。在小孔模型中 h=fH/Z，焦距加倍与相机靠近至一半距离可以产生相同物体图像大小。Mode V/Z 隔离防止普通视频误开启 Z，但无法保证混合运动中的配准边正确。不要将 Check 2b 的负结果解释为所有自动检测方法都不可能，也不要把本阶段说成解决了未知变焦的任意视频。

### 1.1 假设及证伪

| ID | 假设 | 检验 |
|---|---|---|
| H1 | 动态变焦下逐帧焦距比共享焦距有实质深度收益 | O0/O1 |
| H2 | 多锚点 soft fusion 可保护短中焦 | TF vs E6 |
| H3 | 学习权重优于冻结手工权重 | Z-L1/L2 vs TF |
| H4 | 有界 bias 可减轻实际光学配准系统偏差 | Z-L3 vs L2，同一真实域测试 |
| H5 | 焦距改善能转化为米制深度改善并保持时序 | PZ-A，T1/T6/Jitter |
| H6 | 新增 Z 不改变 V 的原有输出 | regression |

H4 不能仅由人工裁剪证明；H5 不可由没有深度 GT 的 SR-RAW 证明。

## 2. 现有代码审计及最小新增模块

以当前 commit 为准：

- [models.py](geoanchor/models.py)：GeoAnchorV 的 anchors 为 [B,4]，整段共用结构/消失点候选，通过 softmax pool 得到标量 Delta；不是逐帧绝对先验接口。EdgeEncoder(dg=7,hid=64) 已实现，末层零初始化，权重 softplus(o+2)+eps，bias 当前无界。
- [lsq.py](geoanchor/lsq.py)：已实现带 padding mask 的批量线性求解；返回 x 和 diag(A^-1)。后者不是天然标定过的不确定性。
- [fallback.py](geoanchor/fallback.py)：V 的 single/short/video 标定阈值；不能机械照搬到 Z。
- [losses.py](geoanchor/losses.py)：V 的 focal / NLL / no-harm / over-correction；Z 需增加序列损失和边监督。
- [CODE_PLAN.md](CODE_PLAN.md)：已有 L0 数据、L1 预计算、L2 纯 PyTorch、L3 训练评测四层原则。
- [原设计](../geofocal-fusion-plan.md)、[评价协议](../evaluation-plan.md)、[Check 2b](../geoanchor_checks/check2b-report.md)。
- [Stage 1](RESULTS_stage1.md)、[Stage 1b](RESULTS_stage1b.md)：单相机捷径、过度修正、短片段置信度失效，以及安全约束的必要性。
- [ZoomAnchor E6](../structfocal/e6_zoomanchor.py)：复用 SIFT/RANSAC 与已有真实变焦评测，不改变旧实验源码。

新增 FrameEncoderZ、Z feature store、Z training-free graph fusion、Z loss、Z train/calibration/eval。复用现有 LSQ；如需改进数值处理，先增加测试，避免 V 或旧 E6 回归。暂不引入 CNN shape encoder、Transformer、端到端 backbone 微调。

## 3. 数学模型及坐标统一

### 3.1 焦距坐标：优先使用归一化焦距

图像可能由不同分辨率裁剪、缩放。不能把不同像素单位下的 f 直接比较。建议图优化在统一处理坐标下进行，主协议为同一序列所有帧同尺寸、保持长宽比。为便于兼容 crop-only 与 SR-RAW 不同尺寸，统一使用：

$$
\phi_t=f_t/W_t,\quad x_t=\log\phi_t,\quad y_t=\log(f_t^{gt}/W_t).
$$

最终 f_t=W_t exp(x_t)，Z_t=exp(x_t)/d_t。对统一 W 的序列，log f 和 log phi 的帧间差完全相同；现有 solve_lsq 不需要改变数学结构。不同 W 时，配准边必须映射到统一归一化坐标再形成 log ratio；不能直接把原始像素空间的相似变换 scale 当成焦距比。需要测试 f、W、d 采用同一 DP2 输入/输出坐标约定，并记录 resize scale。假设方形像素、无显著未校正畸变；非等比 resize 不使用单标量焦距而不作说明。

### 3.2 Absolute anchors

逐帧候选来自原始 DP2 FoV、已冻结 fine-tuned head v2、StructFocal、vanishing points。缺失候选用 mask，不用 0 当成有效 focal。所有有效值为正且 finite。

$$
a_t=\sum_{k=1}^{K}q_{tk}\log\phi_{tk},\quad
q_{tk}=\operatorname{maskedSoftmax}(h_{tk}).
$$

另预测整体 unary precision w_t，区别于候选间混合权重 q_tk。原始 DP2 FoV 作为最低限度绝对锚点；若所有绝对锚点均无效则回退，不能用 eps I 冒充绝对观测。

A1：DP2 原始逐帧 FoV；A2：冻结 FT head v2；A3：DP2 + 结构/消失点候选（可在 val 比较加 FT）。V v2 的段级输出不能复制成所有帧的独立先验；单帧 V 的既有 gate 在 NYU 全回退，须单独验证才使用。第一轮建议仅使用可解释几何特征，暂不使用 248 维 FoV embedding。

### 3.3 Relative edges

对有效配准帧对 (i,j)，约定 i→j 为图像放大：

$$
\ell_{ij}=\log s_{ij},\quad
\tilde\ell_{ij}=\ell_{ij}+b_{ij}.
$$

s 是归一化图像坐标中的相对倍率。固定光心近似下可当作相对焦距约束。EdgeEncoder 输入 log s、log(1+inliers)、inlier ratio、归一化残差、旋转、来源等；可增加空间覆盖率、双向误差、cycle residual。扩展时显式调整 dg 和标准化统计量。

输出 w_ij>0 与有界 bias：

$$
w_{ij}=\operatorname{softplus}(u_{ij})+\epsilon,\quad
b_{ij}=b_{\max}\tanh(v_{ij}).
$$

建议开发集比较 b_max=log(1.05) 或 log(1.10)，初始 bias=0。每条无向边只生成一个有向预测，反向使用负 log ratio 与负 bias，避免矛盾。不是所有配准边都有效；匹配失败直接 mask。

### 3.4 联合优化

$$
\min_{\mathbf x}\sum_t w_t(x_t-a_t)^2+
\eta\sum_{(i,j)\in E} w_{ij}(x_j-x_i-\ell_{ij}-b_{ij})^2.
$$

设 B 为 E×T 图关联矩阵，每行在 i 为 -1、j 为 +1，D_w=diag(w_t)，W_e=diag(eta*w_ij)。

$$
A=D_w+B^\top W_eB,\quad
c=D_w a+B^\top W_e(\ell+b),\quad Ax=c.
$$

代码用 torch.linalg.solve，而非显式逆。可微性来自 d x=A^-1(dc-dA x)，PyTorch 自动求梯度。无边退化为逐帧绝对先验；单强锚点+相对边退化为 ZoomAnchor 的图传播（其硬门控另行复现）。没有绝对锚点时，全局加常数不改变边残差，绝对焦距不可识别。

**权重尺度歧义**：所有权重同比例放大时，忽略 eps 正则，解不变而 diag(A^-1) 变小。因此仅用最终焦距 loss 无法识别绝对 precision。建议对 unary/edge 权重使用固定参考尺度、上下界及全局归一化，固定 eta 的开发选法；如使用不确定性，需要独立 val/dev 标定覆盖率。不要把 raw variance 称作已校准置信度。

### 3.5 Robust graph

先运行普通 LSQ，再可选 IRLS（Huber，2–3 次迭代），用残差更新边权；鲁棒阈值只在 dev 定。第一轮 robust 权重可 detach，避免同时研究复杂梯度路径。记录边残差、连通分量、覆盖率、矩阵条件数。cycle consistency 检查 l_ij+l_jk-l_ik；一致性不等于真实性，一致的相机前进误差仍可能无法识别。每个分量保留至少一个有效绝对锚点；孤立节点使用已冻结的绝对先验。

## 4. Phase 0 — Oracle Diagnosis（训练前必做）

目的：判断焦距轨迹误差是否是动态变焦的主要瓶颈，而不是默认 Mode Z 必然有效。

Pilot 建议：ARKitScenes 开发场景纯变焦 20、SUN RGB-D held-out 开发场景纯变焦 20、ARKitScenes 混合运动 10、Bonn 开发视频 3–5、定焦运动 10。数量为建议，按实际可用数据记录，不使用最终测试场景。纯变焦 7–9 帧；实际运动用可追踪的较密帧间隔。

| ID | 逆深度 | Focal |
|---|---|---|
| B0 | DP2 Video | 默认共享焦距 |
| B1 | DP2 Video | 原始逐帧 FoV |
| B2 | DP2 Single | 原始逐帧 FoV |
| B3 | DP2 Video | GeoAnchor V 共享校准 |
| O0 | DP2 Video | GT 归一化焦距中位数（共享） |
| O1 | DP2 Video | 逐帧 GT focal |
| O2 | DP2 Single | 逐帧 GT focal |
| O3 | DP2 Video | 以 GT 深度拟合逐帧最优尺度，诊断形状/尺度上限 |

O0/O1/O2/O3 全为诊断性 oracle，不列为部署方法。O3 固定损失与有效 mask，例如按 AbsRel 拟合单一正尺度，明确是否截断预测。O1 vs O0 说明共享表示的局限；O2 vs O1 提示视频逆深度本身可能受变焦影响；O3 vs O1 说明焦距与逆深度误差抵消的影响。GT focal 并不是任意预测深度的最优尺度保证。

建议继续投入参考：O1 对 B0 的 AbsRel 相对下降至少 10%，并观察 T1 与 Jitter。若改善有限，优先诊断逆深度、输入归一化、GT intrinsics 与 focal definition；不要用增加 MLP 复杂度代替诊断。即使深度收益有限，也可保留 focal-only 研究结论，但必须缩小声称。

## 5. Phase 1 — S2 训练数据

### 5.1 数据来源与防泄漏

优先复用 ARKitScenes Training Fold 和 SUN RGB-D 非 NYU 子集。原阶段 1b 记录已准备 SUN RGB-D 多相机数据（最多 4000 张），但先检查原始场景、相机内参、RGB/深度对齐、数据可访问性和缓存格式；不假设每一帧已有可用 GT 深度。SUN RGB-D 同相机不同场景的伪视频适用于 V 的固定内参训练，不适用于 Z 的配准边。S2 必须由同一原图/场景生成全部变焦帧。

先划分底层 scene/visit/sequence，再生成增强：

| Split | 来源 | 用途 |
|---|---|---|
| train | ARKitScenes 官方训练 + SUN 非 NYU，约 90% 训练场景 | 梯度 |
| val | 同训练来源余下约 10% 独立场景 | checkpoint、模型与 loss 选择 |
| dev | 已有开发场景及另行冻结的开发序列 | heuristic 参数、gate |
| test | 未参与上述步骤的新 ARKitScenes Validation、Bonn 新场景等 | 最终一次评价 |

排除 E2/NYU/SR-RAW 已用测试场景、既有开发场景及原设计所列排除集；对旧 Bonn 重叠核验后才命名 held-out。SUN 排除 NYU 子集并检查可疑重复；保存场景 ID/原始图 hash。所有同一原图的多个增强必须在同一 split。Train/val/dev/test manifest 独立，训练代码不读 test。记录相机来源及原始 FoV 分布；标准化统计只由 train 拟合。

### 5.2 生成纯变焦 S2

从静止机位的一张 RGB(-D) 图开始，中心裁剪并 resize 到统一尺寸。推荐 5/7/9 帧随机，连续采样 z_max∈[1.5,3]；起始倍数也适当多样化，避免所有序列永远有 1× 广角帧。建议初始轨迹比例：

| 轨迹 | 比例 |
|---|---:|
| linear zoom-in | 30% |
| smooth zoom-in | 20% |
| zoom-out | 20% |
| zoom in/out cycle | 20% |
| step zoom | 10% |

另加少量恒定倍率 identity control（建议总样本的 10%，上述比例在其余样本内归一化），只是防止无变化时产生假轨迹，不是恢复被取消的 S6/S7 自动判别训练。纯变焦和混合运动单独报告。时间标签不用于推断真实变焦倍率。

### 5.3 相机几何、深度和像素对应

裁剪起点 (x0,y0)，缩放 sx,sy，统一使用 K'=A K。常见角点坐标约定：

$$
A=\begin{bmatrix}s_x&0&-s_x x_0\\0&s_y&-s_y y_0\\0&0&1\end{bmatrix}.
$$

若 resize 使用 half-pixel center convention（整数坐标表示像素中心），平移项应改成 sx(0.5-x0)-0.5、sy(0.5-y0)-0.5；实现必须与实际插值库一致。用真实整数 crop 尺寸计算 sx、sy，保持长宽比并记录主点变化，禁止直接使用理论采样 z 作为精确 GT。

同一静态场景点的 Z 不变，仅像素对应变化；GT depth 不乘 zoom。稀疏深度/无效区域避免跨深度边界插值，建议 nearest 或严格有效 mask 传播；RGB 可随机插值。纯变焦帧间对应由 A_j A_i^-1 给出，仅评价公共有效区域。混合运动不可仅用该变换替代真实光流/姿态对应。

Crop-only 评测作为补充，像素焦距不变而 W 变小；归一化 focal 增大。不能将 crop-only 的真实像素焦距错误乘以 z。主训练优先 crop+resize，固定输入尺寸。

### 5.4 随机化与标签隔离

随机 resize 插值、轻度 JPEG、曝光、模糊、锐化（质量扰动独立于 z），跨相机和场景混合；记录增强种子。防止模型通过模糊程度、固定相机 FoV 或场景类别走捷径。不要将 GT K、crop box、z、GT ratio、精确 EXIF 作为主方法输入。生成与 loss 可读标签，推理 API 不接收标签字段。

真实 SR-RAW 的镜头畸变、焦距标称误差、focus breathing 等只是可能原因，不假定合成增强已模拟或解释全部 3–7% 观察偏差。

### 5.5 分阶段样本规模

| Version | 原始图像数 | 序列/图 | 均帧数 | DP2 帧数 | 全帧对数 |
|---|---:|---:|---:|---:|---:|
| Debug | 50 | 1 | 7 | 350 | 1050 |
| Pilot | 300 | 2 | 7 | 4200 | 12600 |
| Main | 1000 | 2 | 7 | 14000 | 42000 |
| Extended | 2000 | 3 | 7 | 42000 | 126000 |

全帧对数按 T(T-1)/2。举例每帧推理 200ms 时，Main 纯 DP2 约 0.78 GPU 小时，不含几何、配准、读写、下载及排队；此耗时是假设不是实测。先用 Debug 实测端到端 throughput、磁盘和 CPU 内存，再决定 Main。单张 FoV / video inverse depth 不同缓存需分别计成本。

## 6. Phase 2 — 离线预计算和 feature store

沿用 CODE_PLAN 四层设计。DP2 冻结，每个输入及配置只推理一次，缓存按模型版本、预处理、序列帧顺序、推理模式、window/overlap、precision 哈希区分。不能直接复用 E2 固定裁剪的逆深度作为动态视频输出。

### 6.1 Frame feature

- 原始 DP2 逐帧 FoV（提取未进行共享聚合的值），冻结 FT-v2 候选。
- DP2 Video inverse depth；Oracle 另缓存 Single inverse depth。
- StructFocal/VP 每帧焦距候选及可用 mask。
- 票数、KDE 峰宽、投票集中度、平面残差、面积/有效点覆盖、VP 数量/残差。
- 可选 shape error proxy（只能来自 RGB/预测或几何，不得使用 GT）。
- W/H 与坐标信息用作合法单位转换，避免输入包含生成标签。先不用 248 维 embedding。

### 6.2 Edge feature

复用 E6 的 SIFT/RANSAC、匹配筛选阈值和原方向约定。保留原始 log s、内点数/比例、归一化残差、rotation、来源；可增 spatial coverage、forward-backward、cycle residual。准确归一化尺度，保存失败原因。不要凭帧序号、真实 EXIF 或生成倍率替代匹配。

| T | 边策略 |
|---|---|
| 5–9 | 所有通过质量检查的帧对 |
| 10–30 | 邻接与 k=2,4,8 多跨度 |
| >30 | 稀疏多尺度 + 可靠关键帧长边 |

记录连通分量、有效边数、最长路径、图密度；长序列避免无条件 O(T²) 配准。缓存 pair 的匹配特征便于消融。

### 6.3 Store contract

| Field | Shape | 说明 |
|---|---|---|
| frame_features | [T,Df] | 可部署特征 |
| frame_anchors | [T,K] | log normalized focal 候选 |
| anchor_mask | [T,K] | bool |
| edge_index | [E,2] | int64，i→j |
| edge_features | [E,De] | float |
| edge_log_ratio | [E] | 相对倍率 |
| frame_mask/edge_mask | [T]/[E] | bool padding |
| gt_log_focal | [T] | label-only |
| gt_depth_path/mask | optional | label-only |
| inverse_depth_path | optional | frozen prediction |
| scene_id/source/seed | metadata | 审计 |

建议训练只加载小特征，深度评价另按需读取 npz，避免复现 FT head v2 的 15GB 缓存导致内存不足问题。归一化参数只在 train fit。训练/推理接口分开，不允许 gt_* 进入模型 forward。

## 7. Phase 3 — Training-free Mode Z（必须先完成）

目标是确认 soft fusion 本身是否优于 ZoomAnchor 硬替换，避免把图优化本身的效果误归因给学习。

绝对先验用候选 log focal 的可靠性加权均值；原始 FoV 保证有效候选，几何证据缺失则不参与。几何权重可用票数、峰宽、覆盖率；配准边初始权重可用 inlier ratio 与残差：

$$
w^{(0)}_{ij}=q_{ij}\exp(-r_{ij}/\tau_r).
$$

参数只用 dev 冻结，权重范围/归一化和 eta 统一，避免大量手工搜索。Check 3c 的常数去偏不是已验证的通用先验，不默认启用。

| ID | 方法 |
|---|---|
| TF-0 | DP2 per-frame FoV |
| TF-E6 | 原 E6 ZoomAnchor 硬替换及原门控 |
| TF-1 | 多绝对锚点，uniform unary/edge |
| TF-2 | geometry-confidence unary，uniform edge |
| TF-3 | geometry-confidence unary + registration-confidence edge |
| TF-4 | TF-3 + robust LSQ |

在开发集比较 A1/A2/A3 anchors、TF variants，固定主 baseline。正式测试同时运行原 E6 与最佳冻结 TF。仅用一个固定广角锚点的软传播不等同原 E6 门控，不能以近似实现冒充原方法。

验收：正确处理 no-edge/断图、长焦改善与短中焦 no-harm；至少得到可复现的 TF 结果后再训练。若 TF 已解决主要问题，学习只作为增量实验。

## 8. Phase 4 — Learned Mode Z

### 8.1 分阶段训练和初始化

| Variant | Trainable | Frozen / disabled |
|---|---|---|
| Z-L1 | Edge Weight MLP | a,w_t 固定；b=0 |
| Z-L2 | Frame candidate mixture q、unary weight、edge weight | b=0 |
| Z-L3 | 从 L2 初始化，先 bias head，再可选联合训练 | DP2/几何/配准冻结 |
| Z-L4（可选） | 绝对残差、uncertainty、robust refinement | 仅前三者成功后考虑 |

初始学习权重最好等于选定 TF 权重，而不是随意改变 baseline：例如 log-weight residual 零初始化，乘冻结 heuristic weight 并 clip；或固定可重现的等权初始化。当前 EdgeEncoder 的 softplus(o+2) 零输出并非权重 1，需要明确归一化或相对于初始化值缩放。bias 从 0 开始；仅 L1 时显式屏蔽 bias 梯度。候选缺失 masked softmax，DP2 可用作默认。学习权重应有固定上下界、相对尺度和监测，防止 collapse。

L2 的 q（多个绝对候选的相对信任）与 w_t（整帧 absolute precision）分开，w_ij 是 edge precision。先做最小 64/128 hidden MLP，不直接扩大主干。L3 学习 bias 的最大范围预注册，方向一致、定期检查饱和比例。

### 8.2 损失

设 y_t=log(f_gt/W)，x_t=log(f_pred/W)。

Focal loss：

$$
L_f=\frac1T\sum_t|\exp(x_t-y_t)-1|.
$$

Sequence loss（邻接与少量多跨度，使用有真值的帧对，与实际 matching graph 可分开）：

$$
L_{seq}=\frac1{|E_s|}\sum_{ij}|(x_j-x_i)-(y_j-y_i)|.
$$

该项要求恢复真实变化而不是把真实变焦平滑掉；常数尺度偏差由 L_f 约束。

Edge bias supervision（L3）：

$$
L_{edge}=\operatorname{mean}_{ij}\rho(\ell_{ij}+b_{ij}-(y_j-y_i)),
$$

rho 用 Huber，阈值预先在 val 固定。mask 低质量/已知错误边，避免强行用有限 bias 拟合完全错误的匹配。可独立监督置信度或边误差，避免 learned weights 将所有难样本降为零。bias L2 正则：

$$
L_b=\operatorname{mean}_{ij}b_{ij}^2.
$$

No-harm：以原始 DP2 **逐帧** FoV 为保护参照（不是 DP2 的共享焦距）：

$$
e_t=|\exp(x_t-y_t)-1|,\quad e^0_t=|\exp(x^0_t-y_t)-1|,
\quad L_{nh}=\operatorname{mean}_t\max(0,e_t-e^0_t).
$$

训练可提高原始预测误差 ≤5% 帧的保护权重，此标签不能用于推理。可选 over-correction loss（沿用 V 的分析，但不要假设焦距偏大必然导致深度退化）。

最小总损失（建议起点）：

$$
L=L_f+0.5L_{seq}+1.0L_{nh}+0.2L_{edge}+0.1L_b.
$$

L1/L2 关掉最后两项；L3 开启。所有损失忽略 padding，先按 sequence 内归一化，再平均序列，防止长序列支配。参数只能在 val 选择，dev 用于推理阈值，最终 test 不用于选择。

### 8.3 可选 Z-Metric 扩展

$$
L_D=\operatorname{mean}_{t,p}\left|\frac{\exp(x_t)}{\hat d_t(p)Z_t^{gt}(p)}-1\right|.
$$

仅对有合法深度真值的 S2 使用，按有效 mask 和评测口径约定。若使用深度监督，需与 Z-Focal（真实焦距监督）区分：焦距校准正确并不保证深度最优，优化 L_D 可能借错误焦距抵消逆深度尺度偏差。两者分别报告焦距和深度指标，不把 metric scale correction 冒充真实相机校准。

### 8.4 训练超参数（建议启动配置）

    optimizer: AdamW
    learning_rate: 0.0003
    weight_decay: 0.0001
    batch_size_sequences: 32
    max_epochs: 30
    early_stop_patience: 5
    frame_hidden: 64
    edge_hidden: 64
    dropout: 0.1
    grad_clip: 1.0
    precision_lsq: float32
    seed: [0, 1, 2]
    bias_max_ratio: 1.05
    loss:
      focal: 1.0
      sequence: 0.5
      no_harm: 1.0
      edge: 0.2
      bias: 0.1

以上是候选而非已验证配置。资源有限先 seed 0 debug，再对冻结方法跑 3 seeds；报告实际 seed 数、均值与离散度，禁止从多个 seed 挑测试最优。相同预算比较各学习变体；val checkpoint 指标预先固定，例如 focal + sequence + no-harm 组合，另记录短中焦是否退化。

### 8.5 Curriculum 与噪声

先小规模 overfit 8–16 序列检查梯度、标签与方向，再扩大。可选 curriculum：

- epochs 1–5：清晰纯变焦，学习基本融合。
- 6–20：多相机、轨迹、插值和随机图像质量，随机缺失边。
- 21–30：受控随机边噪声、少量异常边、序列相关偏差、anchor dropout，训练鲁棒性。

若时间紧，直接混合训练，curriculum 不作必要贡献。边噪声应参考 dev 的实际残差；合成的异常边要记录是否可由推理特征辨识，不要给模型不可能推断的任意噪声标签。序列级系统偏差可能通过 cycle 检查，仍需真实锚点。纯合成训练不能证明真实光学 bias 已被学会。

### 8.6 Debug 监控

每轮记录 train/val focal、sequence、no-harm、edge bias loss；unary/edge 权重分位数及比值、候选选择比例、bias 均值/饱和比例、边误差前后、condition number、grad norm、NaN、有效边覆盖率。检查模型不是全信 DP2、全信边、全回退或只学习相机类型。LSQ 禁止 FP16，必要时 FP64 诊断。Padded scatter 索引保持合法、edge mask 置零。无有效监督的 batch 跳过并计数。

## 9. Phase 5 — Calibration & Fallback

V 的整段 gate 不能照搬为 Z 的独立逐帧硬替换。逐帧开关会把原本连续的焦距轨迹切换成两个来源，造成新跳变。建议优先在 graph 中融合可靠性，最后按序列/连通段执行回退。

| 层级 | 行为 |
|---|---|
| Mode | 普通输入默认 V，不构建 Z 边 |
| Graph | 无锚点、严重退化或数值失败，回退有效 baseline |
| Segment | 置信度不够时整个连通段使用冻结基线轨迹 |

Z 内默认回退候选为逐帧 DP2 FoV（与共享焦距的比较仍报告 B0）；若 dev 决定其他轨迹，明确配置。不要在相邻帧独立开关；连通段边界还需评估接缝。可比较平滑的 log-space blend，不能用无依据平滑消掉 step zoom。门控前后都报告指标。

LSQ 的 diag(A^-1) 只作为 confidence feature，结合覆盖率、残差、绝对候选分歧、图连通性，在 dev 校准阈值/风险。建议画 risk-coverage 曲线、不同焦段的 accepted/rejected 统计。正常短中焦保护不能仅靠所有样本回退来声称成功；必须报告覆盖率和被采纳部分的改善/恶化率。保持 V 回退和既有单元测试不变。

## 10. Phase 6 — 独立测试与数据协议

### 10.1 SR-RAW：真实光学变焦（只评焦距）

E6 官方 50 序列已用于方法发现，不能作为新测试。建议预先按原始场景冻结尚未使用的 450 个官方训练序列。数量以实际下载、可解析 EXIF、排除清单为准。检查是否与 DP2 论文 ZOOM 焦距评价或已有其他方法开发重叠；不能证明 DP2 预训练完全未见这些图像，只能声称本阶段 adaptation 未见。

两种协议：

- **A：synthetic-to-real 零样本 transfer（推荐）**。S2 训练，SR-RAW 新序列只作 test，不参与梯度、超参、门控或 bias 选择。
- **B：真实域适应（可选）**。在看 450 序列结果前预分 300 train / 50 dev / 100 test（按场景，数量可据实际调整），S2+S3 训练，100 held-out。此时不能称合成到真实零样本。

若预计划同时比较 A/B，先锁定共同 100 序列，A 与 B 在该子集同协议比较；A 可另报完整 450 作为额外结果，但如果先看完整 450 后再调 B，不能宣称仍是未见集。若只做 A，则不为 B 调用测试标签。

主方法只用 RGB 与 known-zoom flag，EXIF 真值只供评测。精确有效焦距/比例直接输入属于 oracle，不能作主算法特征。核查 35mm-equivalent/physical mm 到像素焦距的转换、传感器尺寸、resize、主点/畸变、EXIF 可靠性；沿用 E6 同一口径并记录差异。短焦 <50mm，中焦 50–99mm，长焦 ≥100mm，按原始物理焦段定义。SR-RAW 是多焦距照片序列，不把照片顺序冒充连续动态视频，不报告虚构的 metric depth 或视频时间 Jitter。

### 10.2 PZ：动态米制深度测试

| Group | 条件 | 模式 | 角色 |
|---|---|---|---|
| PZ-A | 固定光心、同一场景逐帧动态裁剪 | Z | 主测试 |
| PZ-B | ARKitScenes/Bonn 实际运动 + 动态裁剪 | Z | 混合压力测试 |
| PZ-C | 定焦、相机移动 | V | 负对照与回归 |
| PZ-D | 整段固定 1.5×/2× | V | 固定窄视场回归 |

PZ-A 由新 held-out RGB-D 图生成；PZ-B 用新视频并同步更新每帧 K、GT depth、valid mask、对应关系。建议渐变 1→2、2→1、往返、step 分组；记录实际轨迹，不能将所有动态裁剪都当作纯变焦。对于 Bonn 按既有数据质量局限报告 GT 与相机标定误差。PZ-B 失败不否定 PZ-A，但必须明确仅支持近似纯变焦。

InFlux-Real / InFlux++ Synth 作为 P2 外部验证：前者主要提供动态内参，正式测试真值可能有访问限制；后者具有深度标注的子集才可做 metric depth。使用前核对官方协议、可下载子集与场景划分，不作为本阶段完成的前提。外部参考：https://influx.cs.princeton.edu/ 。

### 10.3 Baselines（同输入/同主干/同有效 mask）

B0 DP2 Video 默认共享；B1 DP2 Video + 逐帧 FoV；B2 DP2 Single + 逐帧 FoV；B3 GeoAnchor V；FT head v2 per-frame；原 E6 ZoomAnchor；最佳冻结 TF；Learned Z-L1/L2/L3；GT focal Oracle（不计胜负）。可加 per-frame EMA 作为时序平滑对照，明确不适用于 step 的滞后风险；FocalUnshrink 按冻结开发参数与同样可用输入公平比较。不能用 test zoom label 选择 FU 参数并当作可部署公平对照。主表中固定 DP2-H checkpoint、预处理、缓存及输入分辨率；H+ 单列，不混报。

## 11. Metrics、预设判定与统计

### 11.1 Focal

沿用 evaluation-plan A2/T6：mean/median absolute relative focal error、signed error、δ10/δ25、每焦段 coverage。定义焦距相对误差 |f/f_gt-1|；如要对 DP2 原论文 δ25，先核对论文定义，不默认与任意 ratio threshold 一致。

增补带方向的 trajectory increment error：

$$
J_f=\operatorname{mean}_t|(x_{t+1}-x_t)-(y_{t+1}-y_t)|.
$$

还报多跨度 k=1,2,4,8 的相对误差、轨迹跨度、最终漂移、真实时间采样已知时的 step lag。SR-RAW 无连续时间则按照片相对焦距关系评价，不伪造 lag。

### 11.2 Metric depth

AbsRel、δ1=max(pred/gt,gt/pred)<1.25 的准确像素比、RMSE；GT depth valid mask 和范围沿用 evaluation-plan 的 P1（段内有效像素汇总、段间平均）并补 P2（逐帧平均），ARKit 0.1–8m、Bonn 0.1–10m 等按原协议。对各方法用完全相同的 clipping/valid mask/resize。主指标不做 GT 尺度对齐；对齐后仅作诊断。不要把 focal accuracy 自动当作 metric depth accuracy。

### 11.3 Temporal consistency

T1：s_t=median(GT_depth/pred_depth)，报告 std(log s_t)、mean |Δ log s_t|、max、整体尺度偏差。T6：焦距轨迹与真实变化。另以可追踪公共有效点 p_k(t) 计算：

$$
e_k(t)=\log\hat Z_t(p_k(t))-\log Z_t^{gt}(p_k(t)),\qquad
J(k)=\operatorname{mean}|e_i(t+k)-e_i(t)|.
$$

报告 k=1,4,8（长视频再加16/32），不对齐版本作为 metric temporal 主评价；如另做 DP2 论文一次全段仿射对齐，需核对正式协议，标为不同指标。纯裁剪精确对应由生成 A_j A_i^-1 提供，仅 eval 使用；混合运动利用有效轨迹或真实位姿，遮挡/动态区域合理过滤并报告覆盖率。T2a/T2b、T3、T4、T5 按已有 evaluation-plan 在数据条件满足时补充。不要在没有 GT 时将光流对齐残差直接解释成真实深度准确性。

V 的恒定比例在特定 log 比值/对齐指标下数学不变，但裁剪、截断、掩码、浮点误差、跨窗口可改变实测；V 新旧版本输出相等为回归检查，与宣称所有 DP2 temporal metrics bitwise equal 不同。Z 无此保证，必须实测。

### 11.4 Proposed preregistration

以下阈值是建议，需在所有新测试前由团队冻结，不能按结果调整。原 E8 的组级要求保留；SR-RAW 3.3% 是旧集结果、不是新集保证。

| ID | 建议判定 |
|---|---|
| ZV1 | SR-RAW 合并 median absolute focal error 相对 DP2 下降 ≥30% |
| ZV2 | SR-RAW 长焦相对 DP2 下降 ≥10%；额外报告相对同集 E6，约 3% 仅为挑战目标 |
| ZV3 | SR-RAW 短焦、中焦及长焦各组不比 DP2 差超过 0.1 percentage point（同一聚合口径） |
| ZV4 | PZ-A AbsRel 相对 B0 下降 ≥10%，δ1/RMSE 不退化 |
| ZV5 | PZ-A T1 jump、GT-based J(1) 不退化，报告多跨度 |
| ZV6 | T6 / signed increment error 不比 B1 差 |
| ZV7 | Learned 相对最佳冻结 TF 的主焦距误差下降 ≥5%，其余主指标不退化（不满足就不声称学习增益） |
| ZV8 | V 冻结版本回归测试一致，普通输入不调用 Z |
| ZV9 | PZ-B 各条件如实报告；若失败，适用范围限定纯变焦 |

深度及时序“不退化”可沿用已有协议的三位小数判定，但必须写明 metric/单位、舍入及容差；额外给原始值、区间和最差样本。SR-RAW 同一组使用同一帧/序列聚合定义，不能混用 mean/median。主指标及全部通过条件在 prereg 说明；V 安全性不等于 Z 的全部目标通过。

### 11.5 统计和安全

同一场景的所有轨迹/裁剪倍率属于一个 cluster；按场景或序列配对 bootstrap（建议 10000 次、固定种子）计算相对改善的 95% CI，不把帧当独立样本；报告有效样本数、coverage、变好/不变/变差比例、最差序列、各相机/焦段/轨迹分组。必要时参考 Wilcoxon 配对检验。强改善声称要求区间支持，点估计无退化不等于统计上证明等价。若无法做足样本量，标明 pilot/exploratory。

## 12. Ablation Matrix

| Variant | Anchor | Edge weight | Bias | Robust | Gate |
|---|---|---|---|---|---|
| A0 | 原始逐帧 FoV | — | — | — | — |
| A1 | 原 E6 | 原 E6 | — | 原 E6 | 原 E6 |
| A2 | 多锚点 | uniform | 0 | off | off |
| A3 | 多锚点 | heuristic | 0 | off | off |
| A4 | 多锚点 | heuristic | 0 | on | off |
| A5 | 固定 unary | learned edge | 0 | fixed | off |
| A6 | learned unary+mixture | learned edge | 0 | fixed | off |
| A7 | 同 A6 | learned edge | learned bounded | fixed | off |
| A8 | 最终冻结配置 | 对应配置 | 对应配置 | 对应配置 | on |

A1 与 A2 验证软融合；A2/A3 验证手工可靠性；A3/A4 验证 robust；A5/A6 验证 unary；A6/A7 验证 bias；最终 A8 与同一候选 gate-off 比较回退增益。比较 learned/heuristic 时保持 robust 及 anchor 配置一致；不能将同时改变多个因素的差异归因于单模块。追加 no-Struct、no-VP、no-FT、adjacent-only vs long edges、S2-only vs S2+S3（若按协议 B）可选。所有负结果保留。

## 13. Engineering Plan：文件组织、入口和验收

以下路径为拟新增/扩展，不声称已经存在。尽量薄封装旧实验，保留 V 的行为。

    part3/geoanchor/
      MODE_Z_TRAINING_PLAN.md
      PREREG_stage2.md
      RESULTS_stage2.md
      configs/mode_z/
        base.yaml
        tf.yaml
        learned_edge.yaml
        learned_weights.yaml
        learned_bias.yaml
        splits.yaml
      data/
        make_zoom_manifest.py
        zoom.py                  # 扩展已有几何变换或薄封装
      precompute/
        mode_z_infer.py
        mode_z_features.py
        mode_z_edges.py
        build_z_store.py
      geoanchor/
        models_z.py              # FrameEncoderZ + 复用 EdgeEncoder
        losses_z.py
        graph_z.py               # 调用 lsq.py
        fallback_z.py
      baselines/
        graph_fusion.py
      train_z.py
      calibrate_z.py
      run_eval_z.py
      scripts/pipeline_z.sh
      tests/
        test_mode_z_geometry.py
        test_mode_z_graph.py
        test_mode_z_no_leak.py
        test_mode_z_grad.py
        test_mode_v_regression.py

建议遵循当前 paths.py / GA_ROOT，把大数据、预测与 checkpoints 写服务器 scratch；Git 仅存源码、配置、精简 JSON/CSV、报告、选定图。保留 provenance：commit、checkpoint SHA、manifest/hash、随机种子、软件版本、预处理、有效样本和失败记录。

### 13.1 最小 forward 伪代码

    # 输入只含推理特征；labels 单独用于 loss
    anchors, anchor_mask = batch.anchors, batch.anchor_mask
    a, w = frame_encoder_z(batch.frame_features, anchors, anchor_mask)
    edge_w, raw_b = edge_encoder(batch.edge_features)
    edge_w = normalize_and_bound(edge_w, batch.edge_mask)
    b = b_max * tanh(raw_b) if learn_bias else zeros_like(raw_b)
    l = batch.edge_log_ratio + b
    validate_components_and_anchors(w, batch.edge_index, batch.edge_mask)
    x, var = solve_lsq(a, w, batch.edge_index, l, eta * edge_w,
                       frame_mask=batch.frame_mask, edge_mask=batch.edge_mask)
    # train: raw x -> loss(x, labels), no hard inference gate
    # infer: segment-level calibrated fallback -> x_final
    focal_px = widths * exp(x_final)
    depth = exp(x_final)[..., None, None] / inverse_depth

Robust LSQ 可在 graph_z 内增加迭代；所有 GT、crop factor、真实 EXIF 从 forward 参数中排除。Frame/edge padding mask 正确广播；无有效帧不运行。focal/逆深度的 reshape 与单位写清楚。

### 13.2 单元测试

- 针孔投影：crop-only 与 crop+resize，含整数 crop、非中心主点和实际像素中心定义，验证同一 3D 点投影一致。
- 同场景深度不乘 zoom；有效 mask 与 RGB/GT 坐标一致。
- 500→750→900px（同宽）理想边、精确锚点恢复；正反方向及归一化宽度改变测试。
- no-edge 等于 anchor；单强锚点特殊设置复现原 E6 LSQ；无锚点分量触发回退；孤立节点不污染其他节点。
- padding/不同 T/E 混 batch；NaN/空边处理；权重同倍缩放在无正则情况下解不变；方差尺度变化。
- FP64 finite-difference/gradcheck；FP32 训练无 NaN，bias 梯度仅在 L3 打开。
- val/test 场景和原图 hash 无重叠；推理不读 GT；已有 V 输出与冻结 commit 相同。
- 同一缓存配置可复现，旧 E2/E6 评估脚本未被修改。

### 13.3 建议运行入口（拟议 CLI，待实现）

    # 冻结配置与 splits，先运行 debug/pilot
    python part3/geoanchor/data/make_zoom_manifest.py --config configs/mode_z/splits.yaml --size debug
    python part3/geoanchor/precompute/mode_z_infer.py --split train --resume
    python part3/geoanchor/precompute/mode_z_features.py --split train
    python part3/geoanchor/precompute/mode_z_edges.py --split train
    python part3/geoanchor/precompute/build_z_store.py --split train
    python part3/geoanchor/run_eval_z.py --experiment oracle --split dev
    python part3/geoanchor/run_eval_z.py --experiment tf --split dev
    python part3/geoanchor/train_z.py --config configs/mode_z/learned_edge.yaml --seed 0
    python part3/geoanchor/train_z.py --config configs/mode_z/learned_weights.yaml --seed 0
    python part3/geoanchor/train_z.py --config configs/mode_z/learned_bias.yaml --seed 0
    python part3/geoanchor/calibrate_z.py --run selected --split dev
    # 冻结后才执行最终 test：
    python part3/geoanchor/run_eval_z.py --run selected --split test

以上命令是接口规划，不是现有可直接运行的命令；实际路径与参数按现有项目根目录和配置习惯统一。Oracle dev 预计算须先于大规模 train；各 split 分别生成 store，脚本支持 resume、失败重试/清单，保存实际命令。

## 14. 执行优先级、Go/No-Go 与资源取舍

课程最终提交时间按原项目记录为 12/11；不保证所有阶段能在剩余时间完成。团队提出 1–1.5 天估计，需由 debug 实测下载、GPU/CPU、共享盘容量和可用时间验证。保留 E9/E10/E11/E12/E15 既有报告关键评测，不让 Z 大规模训练阻塞最终交付。

| 顺序 | 具体任务 | 完成定义 |
|---|---|---|
| P0-1 | PREREG 草案、坐标测试、冻结场景划分 | 无泄漏；GT 变换正确 |
| P0-2 | 小规模 Oracle + Z TF | 诊断图表、可复现软融合 |
| P0-3 | S2 Debug/Pilot 预计算 | 50/300 原图缓存，实测成本 |
| P1-1 | L1 edge weight | val 比 TF 的可解释增量 |
| P1-2 | L2 unary+edge | 固定预算比较 |
| P1-3 | L3 bounded bias | 不伤短中焦；未证明则不选 |
| P1-4 | Dev gate、冻结最终配置 | calib_z.json、hash、commit |
| P0-4 | 新 SR-RAW/PZ 主评价、V 回归 | 统一报告与预设判定 |
| P0-5 | 论文/代码/README/Demo | 可复现且如实表述 |
| P2 | InFlux、真实域适应、复杂运动/长期在线 | 有余力再做 |

决策规则：

- O1 未提供有意义深度收益：先诊断 d_t 与内参坐标，必要时只保留 focal 任务。
- TF 已明显改善且无伤：可直接作为课程最终 Mode Z；学习不达标不强用。
- L1/L2 未超 TF：保留负结果，检查权重 collapse/数据分布；不继续堆复杂模块。
- L3 仅 synthetic 改善：不声称光学 bias 已解决。
- PZ-A 通过而 PZ-B 失败：明确纯变焦适用范围，混合运动作为局限。
- 新测试发现问题：不回头改模型再称原 test 盲测；标探索性并另留新数据。
- 时间不足：先保住 Oracle + TF + 独立小规模 SR-RAW/PZ、V 回归和诚实报告；再砍 L4、InFlux、域适应、复杂图特征、多种子扩展。小规模结果注明样本覆盖不足。

## 15. 论文结果呈现与交付

主线：固定焦距校准（V）与已知变焦的绝对—相对图融合（Z）。同一 DP2 冻结主干、统一米制参数化，不把两条方法当成无关的改进。论文标题候选：GeoAnchor: Geometry-Guided Focal Calibration for Monocular Metric Depth under Fixed and Varying Focal Lengths。

建议图表：

1. DP2 V/shared vs per-frame GT oracle：焦距轨迹和每帧 metric AbsRel。
2. 绝对锚点/相对边/LSQ 的图结构和训练梯度。
3. SR-RAW 短/中/长焦误差 + 分焦段 signed error，E6/TF/learned 同集。
4. PZ-A/B 分组的 focal、AbsRel、δ1、RMSE、T1、T6、Jitter。
5. learned weight/bias 消融及 gate coverage、最差案例。
6. 时间/显存/CPU 预处理成本（端到端而不只 MLP）、V regression。
7. PZ 轨迹图：GT、DP2 shared、per-frame、E6、TF、learned；附相应 RGB/depth/error。

在 RESULTS_stage2.md 保存 prereg commit、实际配置、全部组级数字、失败率、数据排除、样本数、训练/推理开销、所有负结果与未完成任务。正式贡献仅限独立证据支持的部分；没有训练和评测不能称 Z 已完成；真实光学焦距改善不等于米制深度改善；已知变焦不等于自动检测；V 不受 Z 影响不等于 V 已在所有场景优于原 DP2。

## 16. 参考与仓库入口

- [原始方案 2+3 融合设计](../geofocal-fusion-plan.md)
- [代码规划](CODE_PLAN.md)
- [评价规划（T1–T6、P1–P3、E8–E16）](../evaluation-plan.md)
- [Depth Pro 2 焦距研究总结](../depthpro2-focal-summary.md)
- [Check 2b 负结果](../geoanchor_checks/check2b-report.md)
- [Stage 1 结果](RESULTS_stage1.md)
- [Stage 1b 结果](RESULTS_stage1b.md) 与 [预设](PREREG_stage1b.md)
- [models.py](geoanchor/models.py)、[lsq.py](geoanchor/lsq.py)、[losses.py](geoanchor/losses.py)、[fallback.py](geoanchor/fallback.py)
- [Depth Pro 2](https://apple-aiml-research.github.io/ml-depth-pro-2/)；[InFlux](https://influx.cs.princeton.edu/)（可选外部评价，须核验数据许可及标注）。

**最终建议：保持原有 Mode V/Z 分离，将本阶段精力用于已知纯变焦条件下的 soft fusion、轻量学习与独立评测。自动变焦检测、一般相机平移解耦和在线推理留作后续研究。**
