# AIAA3201 Project 3：单图与视频深度调研

**2026-12-03｜组内选题用。** 基于 [TASK.md](TASK.md)、[课程要求摘要](../../SUBMISSION_CHECKLIST.md)、[BASELINES.md](BASELINES.md) 及固定版本的组内结果。论文、官方实现和权重页面核至执行当日；逐条证据与缺项见 [benchmark_evidence.csv](benchmark_evidence.csv)。

- **单图**：已核实的强 RGB-only 米制 NYU 对照，优先用 **UniDepth v1 ViT-L**：原论文预测内参 AbsRel **.0604**、RMSE **.205 m**、δ₁ **98.3%**；EpiDistill 的另一套重评将它报为 **.058 / 98.5%**。先同课程协议复跑它和 **MoGe‑2 ViT-L**，再挑战 Depth Pro 2。后者是新且公开的候选，作者论文未列 NYU 米制结果。域内微调较低的 UniK3D **.0443** 另组，不当零样本冠军。
- **视频**：整段仿射后的相对深度，**GemDepth‑VDA** 是已核实的强论文对照，ScanNet **.066/.967**（AbsRel/δ₁），独立 TAE **.47**；复跑先从有完整公开评测的 **VDA-L** 开始，再跑 GemDepth。绝对米制短片，**Depth Pro 2-H+** 在 Apple 的预测内参 AbsRel 四库平均名次第一，但各数据集并非都赢；在该论文的 ScanNet TAE 表，**π³ .39** 低于 H+ **.51**。三个结果不在同一榜。
- **Part 3 首选**：以课程开发集上实测更强的单图模型做**焦距条件的轻量尺度校准**，先同协议定强对照，再和原模型、全局比例以及 affine 做消融。课内 NYU 证据最容易独立复查，且能防止把“视频更稳”误当成距离更准。当前没有同协议新跑出的外部分数，**不能宣称已超过 SOTA 或已达 5% / 10% 外部阈值**。

## 课程协议和组内可比结果

讲义 §5.3 允许选一项轻量改进，不限定必须继承 Part 2；必须与原方法对照。§6.1–6.2 的课程主定量是 **NYU 单图米制深度**；过山车做**定性**比较，另跑标注视频是补充研究。正式课业还有 6–8 页 CVPR 报告、公开代码和演示等要求，本文件只用于决定 Part 3，未提交至课程或公开仓库。

- NYU：官方 795 开发 / 654 测试，MATLAB 索引减 1；RGB 按原数据转换，使用 filled depth（米），不用 rawDepths。各模型保留官方预处理，输出恢复至 480×640；裁剪 `[45:471,41:601]`；GT 有限且在 0.001–10 m 有效，预测只在评分时裁剪 0.001–10 m；无逐图中值、尺度/仿射对齐，也不输入 GT 内参。每图算 AbsRel、RMSE、δ₁（严格 <1.25），再等权平均；对无效预测预先固定处理并报告覆盖，不按模型挑像素。
- Part 1A：15 对 Middlebury v3 trainQ，双目 SGBM 用标定，视差 MAE 1.9743 px（场景等权），覆盖率 75.98%；MAE 只在有效预测与有效 GT 交集算。不与单图米制模型排名。[固定结果](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part1/classical_stereo/results/sgbm_final/REPORT.md)
- Part 1B / 2B：相同 70 帧、24 fps（源文件不足 100 帧，按实际帧数记），DA V2-S 逐帧 FP32 / VDA-S 离线 FP16，640×360，模型输入尺寸参数 518；各自全片固定归一化、同色表，比较改法时冻结其未改方法的归一化。没有 GT，不报米制精度。固定旧口径下 Farnebäck 补偿残差 0.0284→0.0145（低 48.94%），帧间尺度变化约 1.4%→0.3%；这不是论文 TAE。组内后续 M1–M5 口径不同，不混用。[固定观察](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part2/part1b-2b-observations.md) · [12 月 2 日进展](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/fa858d299fdf420fdd1849842a675a9411f831d4/part3/part3-progress.md)

| NYU 课程内同协议，按硬件分组 | AbsRel ↓ | RMSE m ↓ | δ₁ ↑ | 边缘 F1 |
|---|---:|---:|---:|---:|
| CPU FP32 UniDepthV2 ViT-S，level 0 | .110923 | .393103 | 89.4488% | .5002 |
| CPU 同模型＋开发集常数倍率 | .103204 | .388834 | 89.7799% | .4933 |
| CPU 同模型＋开发集尺度与偏移 | .101196 | .390030 | 89.8715% | .4965 |
| CPU 同模型＋尺度偏移与引导滤波 | .101071 | .388172 | 89.8959% | .4445 |
| H100 FP16 同模型 level 0，原始 | .110800 | .392918 | 89.4782% | — |
| H100 同设置＋开发集倍率 | .103119 | .388757 | 89.7996% | — |

CPU 原始→组合 AbsRel 减 .009852（8.88%），RMSE 减 .004931 m，δ₁ +.4471 个百分点；**这是对课程内部旧模型**。仅尺度偏移已经达到 8.77%；滤波额外只降低 .000125（相对仅校准 0.124%），边缘 F1 却从 .4965 降到 .4445。H100 原始→校准是 6.93%，不是同一个 CPU 实验。焦距与尺度偏差相关约 0.54，仅作机制假设，不能当因果或迁移保证。[CPU 原始](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part2/metric_depth/results/nyu_test_vits/REPORT.md) · [CPU 消融](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part3/round2_calibration_refinement/results/round2_v1/REPORT.md) · [H100 固定结果](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part2/metric_depth/results/nyu_gpu_resolution_v1/REPORT.md)

评分分母要写两套：下降量 `(b−x)/b`，上升量 `(x−b)/b`，同时列原始值、绝对差、相对百分比。以 CPU AbsRel .110923 为分母，5% 上限 .105377、10% 上限 .099831；现有 .101071 已跨内部 5%、未跨 10%。外部强对照必须实际在同一课程协议测得 `b_ext`；门槛分别为 `0.95*b_ext` 与 `0.90*b_ext`。不能用此表 .101071 除论文另一协议的分数。老师认可哪个外部对照及正式分母未在现有材料中确定；其它主指标要同向，边缘守住，不把单个改善当承诺成绩。
## 单图对比：RGB → 米制深度

表内数值均为作者或论文比较方报告值，AbsRel 统一为小数；没有一行是本次在课程协议下新跑出来的值。NYU 同名并不保证用同一版 GT、crop、平均或训练划分。排名只在同一来源协议组内有效。

| 协议组 / 方法 | NYU AbsRel ↓ | RMSE m ↓ | δ₁ ↑ | 输入、机制、可复跑性及出处 |
|---|---:|---:|---:|---|
| U1 · UniDepth v1 ViT-L，零样本 | .0604 | .205 | 98.3% | RGB＋模型估计 K；显式相机表征与米制点图。[表8 ‡](https://arxiv.org/html/2403.18913#A1.T8) · [官方代码](https://github.com/lpiccinelli-eth/UniDepth) · [1.39 GB 权重](https://huggingface.co/lpiccinelli/unidepth-v1-vitl14/tree/main) |
| U1 · UniDepth v1 ConvNeXt-L，零样本 | .0633 | .232 | 97.2% | RGB＋模型估计 K；不拿 GT K 行混排。[表8 ‡](https://arxiv.org/html/2403.18913#A1.T8) |
| U1-K · UniDepth v1 ViT-L，零样本 | .0578 | .201 | 98.4% | **输入 GT 内参**，不满足课程 RGB-only 对照。[表8](https://arxiv.org/html/2403.18913#A1.T8) |
| E2 · UniDepth v1 / V2，零样本、RGB 子组 | .058 / .077 | — | 98.5% / 95.8% | EpiDistill 作者重评；EpiDistill 加到 V2 的 NYU 行仍为 .077/95.8%。同表 MoGe-2 .077/94.5%，Depth Pro .098/91.8%。不把 .058 与 U1 的 .0604 当改进。[表2](https://arxiv.org/html/2607.15600v2) |
| M3 · MoGe-2 | .0690 | — | 96.7% | 同表预测 K；学习点图几何和米制尺度。[MoGe-3 表 C.1](https://arxiv.org/html/2607.17967v2#A3.T1) · [代码](https://github.com/microsoft/MoGe) · [ViT‑L normal 权重](https://huggingface.co/Ruicheng/moge-2-vitl-normal/tree/main) |
| M3 · MoGe‑3‑L Step0 / Step3；G Step3 | .0710 / .0843 / .105 | — | 96.4% / 95.4% / 94.1% | 多阶段提高几何细节，不保证米制尺度；公开 L/G 推理权重不等于每个中间阶段都发布。[表 C.1](https://arxiv.org/html/2607.17967v2#A3.T1) · [L 权重](https://huggingface.co/Ruicheng/moge-3-vitl/tree/main) |
| M3 · DA3 / UniDepthV2 / UniK3D | .0774 / .106 / .0988 | — | 94.4% / 92.8% / 92.8% | MoGe‑3 作者表 C.1 的对照行，不换用各自论文成绩。 |
| DA11 · Depth Anything 3 米制行 | .070 | — | 96.3% | 官方 Metric‑Large 和 Nested‑Giant‑Large 不同；论文行最终采用的 K／调用设置应复核，暂不判定等同课程 RGB-only。[附录表11](https://arxiv.org/html/2511.10647#S7.T11) · [代码与模型说明](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-zoo) · [Metric-L 权重](https://huggingface.co/depth-anything/DA3METRIC-LARGE) |
| FG2 · FoundationGeo Stage II | .102 | — | 93.0% | 像素方向/重力等空间场增加跨域几何约束；七域均值 .148/80.8%，不是 NYU 成绩。Stage I 非米制；v1.1 已发布，不把论文 v1 的成绩移给 v1.1。[表2](https://arxiv.org/html/2607.11588#S4.T2) · [官方代码与评测](https://github.com/mx-liu6/FoundationGeo) · [论文对应权重](https://huggingface.co/mxliu-hku/FoundationGeo/tree/main) · [v1.1](https://huggingface.co/mxliu-hku/FoundationGeo-1.1/tree/main) |
| FT · UniDepthV2 ViT-L / Metric3D v2 | .0468 / .0470 | .180 / .183 | 98.8% / 98.9% | NYU 域内训练/微调比较，非零样本，亦非同等 795 图轻量适配；按表中监督和内参设置复核后另表使用。[UniDepthV2 表Ⅴ](https://arxiv.org/html/2502.20110) |
| DP2 · Depth Pro 2，单图模式 | — | — | — | Apple 单图米制表2与表8 **没有 NYU**；近期值得实跑，不是 NYU 已证 SOTA。[论文](https://arxiv.org/html/2611.26603v1) · [代码与权重](https://github.com/apple-aiml-research/ml-depth-pro-2) |

**读法。** 已核实来源中，UniDepth v1 ViT‑L 是优先的 NYU RGB-only 米制强对照：其作者为 .0604，EpiDistill 的相对可比子组提供独立的 .058 线索，但两数字不能相减。MoGe‑2 在 MoGe‑3 作者的 NYU 桌面上胜过该表列出的 MoGe‑3 变体。Depth Pro v1 用专门的多尺度训练与边缘监督，同时估计焦距；原论文表不等于 NYU 本协议，其 E2 结果可用于定位差距。[Depth Pro](https://arxiv.org/abs/2410.02073) · [官方代码/权重](https://github.com/apple/ml-depth-pro)。[MD2E](https://github.com/2J472no/MDE) 仍是可能更强的重点待查项：补充材料和作者资料存在，但本次未能从可访问原主表核实流传的 .057/.212，也未定位官方可下载的复跑权重；不把传引值列成第一。[CVPR 补充](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Ning_MD2E_Modeling_Depth-to-Edge_CVPR_2026_supplemental.pdf) [FlowMoDE](https://arxiv.org/abs/2610.41190) 表中 .040/98.1% 走相对深度先例，未证实完全不依赖 GT 对齐，不进入绝对米制。带 ToF 输入的 LiteSense 即使同数据集也另组。其他多视角模型只在确定其单帧输入时才能进入此任务。

补充隔离对照：[UniK3D 表16](https://arxiv.org/html/2503.16591) 的 NYU 域内微调 .0443/.173 m/98.9%；[SharpDepth 表1](https://arxiv.org/html/2411.18229) 的 NYU 未对齐度量值为 .06/97%，精度只有两位小数，不据此和 .0604 排先后，其扩散细化主要用于边缘。

**接入易错处。** DA3Metric-Large 官方换算为 `focal_px * raw / 300`，焦距必须在对应推理坐标系；如用模型估计或训练中位焦距，分别标为推断与先验（测试真值不注入），也可选官方 DA3Nested‑Giant‑Large 的米制输出独立核数，但不能把变体混用。Depth Pro 2 的 RGB-only 路线要显式不用 EXIF 焦距、传 `f_px=None` 让官方估计，保存 float 米制 z-depth，而非彩色图或视差。MoGe 取 metric `depth`，保留 mask 但不拿模型 mask 悄悄缩小评测 GT。公开模型页不代表已经成功下载、加载或完成评价。
## 视频对比：分开看相对深度、绝对米制与时序稳定性

A/δ = AbsRel（小数）/ δ₁（0–1）；TAE、轨迹 jitter 按各原表单位。**只在同表同列看名次**；ScanNet 与 ScanNet++ 不同，短/长、离线/流式也不互换。

| 协议 / 方法 | Sintel | Bonn | ScanNet | KITTI | 机制、代码与限制 |
|---|---:|---:|---:|---:|---|
| G1 · GemDepth-VDA | .157/.827 | .051/.978 | .066/.967 | .071/.955 | VDA ViT-L 加位置/姿态嵌入与交替时空注意力。[表1](https://arxiv.org/html/2605.10525v4) · [代码/评测](https://github.com/Yuecheng919/GemDepth) · [权重](https://huggingface.co/YuechengLiu/GemDepth/tree/main) |
| G1 · VDA（GemDepth 作者对照） | .295/.644 | .071/.959 | .089/.926 | .083/.944 | 时空模块和窗口拼接；相对与 metric 使用不同权重。[官方代码与权重](https://github.com/DepthAnything/Video-Depth-Anything) |
| G1 · RollingDepth | .417/.375 | .088/.931 | .102/.901 | .107/.887 | 多步长片段和全局对齐；代码与权重公开，该项目官方测试集评测标待发布。[实现](https://github.com/prs-eth/RollingDepth) |
| I1 · ICDepth | .250/.749 | .053/.979 | .076/.952 | .061/.968 | 视频扩散的上下文条件；公开实现和评测，预训练模型需接受条款。[表1](https://arxiv.org/html/2607.01677v1) · [官方代码](https://github.com/alexhe101/ICDepth) |
| I1 · VDA（ICDepth 作者对照） | .383/.629 | .053/.975 | .075/.954 | .078/.950 | 同一短片口径：ICDepth 未在 ScanNet 超过这一行，Bonn 的 AbsRel 持平。 |
| D1 · DVD 原版权重，短片 | .445/.667 | .047/.971 | .055/.974 | .067/.967 | 生成先验配确定性估计；短长独立，公开原版和 v1.1 权重，不能互代；原评测完全对齐尚未验证。[表1–2](https://arxiv.org/html/2603.12250v1) · [实现](https://github.com/EnVision-Research/DVD) · [权重](https://huggingface.co/FayeHongfeiZhang/DVD/tree/main) |
| D2 · DVD 原版，长片 | — | .053/.978 | .073/.977 | .076/.956 | “—”是未列，不是零；作者长片设置，具体每序列截取长度待核。 |
| C1 · DepthCrafter 1.0.1 | .270/.697 | .071/.972 | .123/.856 | .104/.896 | 视频扩散先验，强调短片逐帧结构与一致性，推理更重；Sintel 约50 / Bonn、KITTI 110 / ScanNet 90。[作者表与评测](https://github.com/Tencent/DepthCrafter) · [权重](https://huggingface.co/tencent/DepthCrafter) |
| A9 · Depth Pro 2-H+ 米制，预测 K | .620/.414 | — | — | .077/.972 | 同一骨干处理图像和视频，用多帧提高绝对尺度与边缘一致性；本表 Spring .405/.450、DyDToF .125/.948。AbsRel 平均名次 2.5（该表最佳），单数据集不是都最好。[表3、9、附录 F](https://arxiv.org/html/2611.26603v1#A2.T9) |
| A12 · π³ / DVD / Depth Pro 2-H+ / VDA-L（TAE ×100） | H+ 2.05（表内最低） | — | .39 / .48 / .51 / .55 | — | 170 帧 ScanNet；米制模型也对齐后再评分，不能解释作绝对测距。π³ 的 .39 甚至低于 GT 的 .44，不能只看 TAE。[表12](https://arxiv.org/html/2611.26603v1#A2.T12) |

- **G1**：作者在逆深度中对每段有效像素做一组尺度＋偏移再评价；Sintel 约 50 帧，其余三库 500 帧。GemDepth 相对同表 VDA 的 ScanNet AbsRel 降 .023（25.84%）、δ₁ +.041（+4.1 个百分点）；另一个固定的 ScanNet TAE 表为 .47 对 .57（低 17.54%），不能把空间表的 500 帧视为同一次 TAE 测试。[评测实现](https://github.com/Yuecheng919/GemDepth/blob/main/evaluation/eval/eval.py#L77-L97) · [表2](https://arxiv.org/html/2605.10525v4)
- **I1 / D1 / C1**：各作者的相对深度脚本，不能拿大约相同帧数或观察到的一列混排。ICDepth 表3 的 ScanNet++ 500 帧 TAE 2.61 对 DepthCrafter 3.07，与 ScanNet 0.x 不同。DVD 报表用 AbsRel×100，这里换回小数。注意将不同对齐空间、拟合粒度、GT 掩码和裁剪记在运行清单。
- **A9**：Apple 统一短片最多 50 帧，预测内参列，米制分数不拟合 GT 尺度。KITTI 同表最低的 UniDepthV2-L .067 低于 H+ .077；Sintel 同表 MoGe-2-L .448 低于 .620，Spring 同表 MapAnything .065 低于 .405。H+ 在 DyDToF 预测内参列 .125 领先。Apple 的相对深度表11逐帧仿射，对齐后 δ₁ 不能和 A9 米制混用。
- **A12**：Apple 每段裁剪最小二乘仿射；ScanNet 例外用 170 帧，H+ 64 帧缓冲、32 帧重叠。其表5 的 GT 轨迹 jitter×100 中 H+ Sintel 1.39 / Spring .86（平均名次最佳；Spring VeloDepth .72 更低），又是独立指标。模型代码和权重可见，但 Apple 未发布原论文训练/评测工具；可做自建公共协议下的推理比较，不保证精确复刻论文表。[官方代码](https://github.com/apple-aiml-research/ml-depth-pro-2) · [H 权重](https://huggingface.co/apple/DepthPro2-H/tree/main)
- **因果在线另开一组**：VeloDepth 将 RGB 运动与关键帧上的深度结合，流引导传播并学习残差；其表7 ScanNet 米制 δ₁/τ₅：91.9%/91.4%，逐帧 UniDepthV2 96.2%/85.7%。它展示稳定性可能以精度为代价。[论文](https://arxiv.org/html/2512.10725v1) · [代码](https://github.com/lpiccinelli-eth/velodepth) · [权重](https://huggingface.co/lpiccinelli/velodepth/tree/main)。近期 LinearVGGT 表2 只拟合整段一个 GT scale，Bonn 在线 .052/.969，离线 π³ .049/.975；不是不对齐米制，未核实公开推理权重。[论文](https://arxiv.org/html/2611.33650v1)
- **复跑资源**：VDA-S/L 相对权重和[官方 benchmark](https://github.com/DepthAnything/Video-Depth-Anything/blob/main/benchmark/README.md)是第一道冒烟测试。VDA 作者的 A100 典型 FP16 配置 S 约 6.8 GB、L 约 23.6 GB；GemDepth README 32/10 默认约 44 GB、16/6 约 25 GB、8/4 约 15 GB，均为作者条件，实际保留余量。缩窗单列，分清输入长度、重叠、未来帧和延迟；不能把低显存结果标成官方默认复现。π³ 是 Apple 时序表的可复查压力对照，权重约 3.83 GB，不能替换成 π³X。[代码](https://github.com/yyfz/Pi3) · [权重](https://huggingface.co/yyfz233/Pi3/tree/main)
## Part 3 建议与实验顺序

**首选：以实测更强的公开单图模型为起点，做开发集上的焦距条件尺度校准。** 优先跑 UniDepth v1 ViT-L、MoGe‑2 ViT-L，再挑战 Depth Pro 2（S 先验通，L/H+ 按显存）和适当的 DA3。优先单图不是因为已有 8.88% 可承诺复制，而因为 NYU 有固定米制真值、同协议对照成本较低、已有尺度诊断；而组内视频改法在有 GT 子集尚未改善 AbsRel，且 GemDepth/Depth Pro 2 把外部基线抬高。先锁预算和候选，再以开发集表现选正式 Part 3 主线；不要根据 654 张测试分数来切换方向。单图方案可以在压缩图尺寸导致焦距误差、室内窄/广视角或尺度尾部样本中受益，但“强模型自己估计焦距”也可能令新校准无收益。

### 单图方案：以相同数据预算比较适配方案

1. **冻结输入与版本。** 从 [固定 Part 2A 运行说明](https://github.com/cxiang359/aiaa3201-monocular-metric-depth/blob/ca17380896bef38db3f1f1b41f0dae2904f9c314/part2/metric_depth/README.md) 复现旧基线；从官方站取得 labeled MAT、官方 splits 和相应权重，记录文件 SHA-256、代码 commit、权重 revision、输出语义、裁剪、RGB 处理和实际 focal 坐标。先用开发中的 3 张核对深度单位、数据索引和官方预测，再将每模型的 float32 原始预测和 K 缓存。模型加速选项必须先锁；旧 CPU FP32 保留，外部与改法在同台机器同精度另出一组。
2. **落实共同 evaluator。** 已有 baseline CLI（下方）只跑 ViT-S；其他模型做独立薄适配，统一返回 `depth_m` 和可选 `fx_px`、`input_shape`、有效性。所有图的 K 若需换坐标，则和 crop/resize 一起转换，焦距特征用 `log(fx / width)`。先以历史预测/测试夹具确认 evaluator，再冻结。汇总固定 test 样本全集，失败图不得悄悄跳过。
3. **最小消融。** 每个参选的强模型保留 R0 不改；R1 固定倍率；R2 全局 affine；R3 `d' = d * exp(a + b * clamp(log(fx/width) - m, l, u))`（无可靠 focal 回退 R1）。只拟合预测特征；GT 只作开发集优化目标，最终测试从不输入。初始用 654 开发拟合 / 141 场景分离验证的组内分法，核对 scene ID 无交集；再成对做场景划分的稳健性检查，从同等 795 标签额度给强模型也做 R1/R2，最后冻结规则，在全 795 重拟合一次。R3 不先加滤波；展示“为何不是常数倍率、为何没靠边缘模糊”的消融。
4. **决策关卡。** 开发集合按场景 bootstrap 成对比较（固定种子与重采样清单），预先要求 R3 相对开发选出的强对照及相同预算 R1/R2 有一致改善；冻结测试后以 AbsRel 为主，RMSE 和 δ₁ 不向坏，边缘 F1 下降不超过预先声明的 1 个百分点，报告置信区间和失败数，并把 5%/10% 与统计区间分别解释。分组查近/中/远、遮挡边缘、低纹理、不同焦距与误差尾部；边界 F1 算法、阈值和单位固定为组内代码。若只比旧 ViT-S 变好、强模型上无收益，照实报告，不宣称超过外部强对照。校准阶段预计只增一次逐像素乘法与小量算术；建议同机单图增加 ≤10% 用时、≤5% 出峰显存作为工程目标，实测确认。
5. **应用示范。** 同一图以未改强模型为基准做固定焦平面的虚化或点云，展示细边缘、玻璃/反射等三类真实困难样本。固定阈值、焦平面、颜色、相机参数来源和视角；美观不是新指标。

已核上游/组内命令（新目录，不覆盖历史；实际执行前确认仓库依赖和设备）：

```bash
git clone https://github.com/cxiang359/aiaa3201-monocular-metric-depth.git aiaa3201
git -C aiaa3201 checkout --detach ca17380896bef38db3f1f1b41f0dae2904f9c314
cd aiaa3201/part2/metric_depth
git clone https://github.com/lpiccinelli-eth/UniDepth.git vendor/UniDepth
git -C vendor/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6
python -m pip install -r requirements-inference.txt
python prepare_assets.py --workers 8
python -m unittest -v test_part2
python -u run_part2.py --device cpu --max-new 3 --output results/part3_smoke_vits
python -u run_part2.py --device cpu --output results/part3_course_vits_new
python verify_part2.py --output results/part3_course_vits_new
```

上面的组内 `--max-new 3` 是测试集前缀 plumbing 回归，只确认 I/O、不能挑参数或选模型；开发集试跑由适配器明确给开发 ID。复跑的每个适配器写出输入路径/图像 ID、版本、模型 settings、GT 独立评分命令与 raw 输出格式。按显存选择新 GPU run，不能直接把历史 FP32 与新 FP16 差异归因给方法。

### 视频候选：带置信门控的低频 FlowFuse

1. **相对视频路线先验证可比性。** 用官方 benchmark 固定序列、帧数、步长、crop、mask、对齐空间与粒度。先 VDA-S 对管线、再 VDA-L、然后 GemDepth‑VDA；第一个预测文件检查分辨率、float 格式和 inverse-depth 方向。优先 ScanNet 同序列空间指标，并单独执行[官方 TAE 脚本](https://github.com/DepthAnything/Video-Depth-Anything/blob/main/benchmark/eval/eval_tae.sh)固定 20 场景、索引 10 到 180（右端不含）和脚本规定裁剪。GT 相机位姿/内参只供评价重投影，不作为 RGB-only 推理输入。加 Sintel 动态遮挡和一段 Bonn 动态室内压力验证，不能拿不同测试协议的论文值作为分母。若选择米制路线，另跑 Depth Pro 2 与 VDA Metric + 不对齐的空间指标，原相对模型不能被称为米制。
2. **最小实现。** 先选一个公开强视频模型作锚点与同模型不改基线，配一个高细节单帧模型；在同一输出表示和无 GT 对齐下，只对低频尺度/偏移做跨帧融合。以冻结的 RAFT 或 Farnebäck 前后向一致性、遮挡和 RGB/深度冲突决定混合权重；遮挡/硬切/大真实运动保留当前帧；高频边缘走当前单帧并限制残差。候选为 **离线**（如果用未来帧）；流式另设无未来帧和首帧延迟。现有 VeloDepth 是学习式流传播的更强参考，但不要把普通平滑说成等价。
3. **消融和通过条件。** R0 原视频模型，R1 无条件平滑，R2 去流，R3 去遮挡及置信门，R4 去视频低频锚点，R5 完整；保证 R1–R5 同模型和测试帧。报空间 AbsRel/δ₁、TAE、边界、窗口接缝、遮挡覆盖与前后响应；有 GT 的动态像素报告深度变化幅/相位，不把同一份用于融合的光流当唯一评分器。主条件：相对同协议强基线 TAE 至少低 5% 且 AbsRel/RMSE 不上升、δ₁ 不下降、GT 动态变化幅度保留至少 95%（相对 GT、有覆盖时），边缘 F1 不降逾 1 个百分点。若未过，回到单图选题；不把定性视频当补救分数。
4. **算力与定性演示。** 单块设备先跑两条短 dev clip，记录命令、显存、首帧延迟以及总 FPS；候选包括两模型、流、变换和拼窗实际累计开销。同台比较可按 ≤2× 基线端到端耗时做首轮筛查。过山车用原 FPS、同帧和固定归一化，补穿越遮挡、接缝及真实运动，不以无 GT 平滑的数值判断精度。组内实测 A6000 条件 DA V2-S 63.4 ms/帧端到端、VDA-S 83.3 ms/帧摊销（首帧等窗口），历史条件不等同外部 GPU 宣称。

团队接手优先交付：固定模型与评测清单 → 一份同协议 baseline CSV → 冻结单一改动和失败门槛 → 一次独立 654 图评价与演示。数据/权重/GPU 条件本次未满足，**本次没有下载整套权重或执行新推理、训练和 654 图重跑**；已核课程原文与固定版本组内报告，并查论文表、官方实现和公开权重列表。下一轮才记录推理版本、命令、耗时与完整度。使用 AI 辅助做了文献检索和整理，组员应复查引用、按课程规定披露，并自己完成课程提交。
