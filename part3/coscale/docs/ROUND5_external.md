> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# Round 5 正式结果：CoScale 在 2/3 套新基准上三指标同步改善

**2,225 张全部完成。CoScale 相对原始 Depth Pro 2‑H+：AbsRel 下降 3/3，三指标同步改善 2/3；同步改善且至少一项相对提升严格超过 5% 和 10% 均为 2/3。** 结论只适用于本轮冻结划分。建议把 CoScale 保留作跨域候选，**不要全域替换 H+**；KITTI 类场景优先保留更简单的 CoScale-S 作对照，DIODE 室内尤其需要防止阈值准确率下降。

| 数据集 | 张数 | AbsRel ↓，H+ → CoScale | δ₁ ↑，H+ → CoScale | RMSE ↓，H+ → CoScale | 三项同步改善 |
|---|---:|---:|---:|---:|:---:|
| DIODE 官方验证集 | 771 | 0.962222 → 0.891805（误差降 7.32%） | 69.22% → 66.14%（−3.08 pp） | 15.5962 → 14.7806 m（降 5.23%） | 否 |
| KITTI selected validation | 1,000 | 0.115824 → 0.086520（降 25.30%） | 88.56% → 95.61%（+7.06 pp） | 3.2068 → 2.8063 m（降 12.49%） | 是 |
| ETH3D 公开训练划分，13 场景等权 | 454 | 0.114300 → 0.090335（降 20.97%） | 88.00% → 93.15%（+5.15 pp） | 0.8862 → 0.7461 m（降 15.80%） | 是 |

δ₁ 的相对变化分别为 −4.45%、+7.97%、+5.85%。ETH3D 逐图等权副表也同方向：AbsRel −18.36%、δ₁ +5.28 pp、RMSE −13.81%，仍以场景等权投票。DIODE 联合 80 m 口径为 AbsRel 0.474647 → 0.453000（降 4.56%）、δ₁ −3.08 pp、RMSE −3.97%。联合截断同时改变有效标签支持和预测截断，不能把两口径差值单独归因给远距离像素。

## 收益来自哪里

- **DIODE：**室内 325 张 δ₁ 79.15% → 68.16%（−11.00 pp），AbsRel 0.164674 → 0.173732；室外 446 张三指标改善，AbsRel 1.543395 → 1.415064，δ₁ 61.98% → 64.67%。整体 δ₁ 在 CoScale-S 阶段已从 69.22% 降到 66.30%，CoScale-SV 再降至 66.13%，CoScale 补洞仅小幅回升到 66.14%，不能把下降都归咎于整图切换。全幅 H+ 有无效值 280 张，AbsRel 216 胜 / 0 平 / 64 负，均值改善 0.19896；全幅无无效值 491 张，199 胜 / 4 平 / 288 负，均值反而恶化 0.00289。全幅分组不等价于有效评测区域内含洞。DIODE δ₁ 配对分组 95% 区间为 −8.81 到 +2.00 pp，点估计下降，不能称已显著下降。
- **KITTI：**CoScale-S 单独已达 AbsRel 0.086542、δ₁ 95.61%、RMSE 2.8079 m。CoScale 相对 CoScale-S 的额外 AbsRel 降幅约 0.025%，CoScale-SV→CoScale 的 AbsRel 为 16 胜 / 983 平 / 1 负。Student 单独 RMSE 2.7441 m，优于 CoScale，但 AbsRel 0.088668 和 δ₁ 94.22% 不及 CoScale。不能说融合所有指标都强过辅助模型。
- **ETH3D：**CoScale-S 的 AbsRel 0.088838 和 δ₁ 93.68% 优于 CoScale；CoScale 的 RMSE 稍好。CoScale+LR 三项略优于 CoScale（差距分别约 0.000096、0.013 pp、0.00293 m），不是新方法大幅获益的证据。CoScale 对 H+ 的配对场景 bootstrap 95% 区间：AbsRel 改善 0.01380–0.03352，δ₁ 改善 2.37–7.95 pp，RMSE 改善 0.0761–0.2053 m。H+ 是本集 RMSE 较好的单模型；MoGe 单独在 AbsRel 较好，Student 单独在 δ₁ 较好。CoScale 在本集三项均优于三种单模型。
- **分支：**整图选 Student 的次数为 DIODE 29/771、KITTI 1/1,000、ETH3D 33/454；相应的非零补洞计数为 264、525、166 张。核对了分支输出哈希：选 Student 时，CoScale、CoScale-HF1、CoScale+LR、Student+Fill 同图。保留 H+ 时，CoScale-S、CoScale-SV、CoScale-HF1 同图。因此 CoScale 对 CoScale+LR 的差别只发生在保留 H+ 的分支。补洞次数是全幅算法记录，不是评测掩码内的修改次数；原始稠密输出未复原，不能精确给出有效像素修改比例。

## 反例和后续

[DIODE 最大退化、KITTI 最大退化、ETH3D 最大退化与六个其他选例](../external/results/case_index.csv)均按逐图未舍入的 AbsRel 改善排序，偶数取下中位，按源 ID 排序处理并列。最大的三个反例中，DIODE `00022_00195_outdoor_170_050` 切 Student 后 AbsRel 0.18249→0.44761，δ₁ 98.61%→0.39%；ETH3D `playground/DSC_0594.JPG` 同样切 Student，AbsRel 0.16150→0.33771，δ₁ 99.95%→13.51%；KITTI 最差例仍保留 H+，AbsRel 0.09040→0.18715，所以风险也包括尺度调整。反向例中，DIODE 最大 AbsRel 改善的图仍出现 δ₁ 退化，说明大误差压缩不等于更多像素跨过 1.25 门槛。

**下一轮只预注册一个假设：**对 RGB 推理产生的全局尺度调整加入单一保守门槛，在全新未使用数据上检验是否保留近似 CoScale-S 的收益，同时减少 DIODE 室内 δ₁ 回退。此次不据结果改动规则。以往 Sintel 300 张外测 AbsRel 仅下降约 2.32%、δ₁ 下降 1.79 pp；NYU 开发及其他历史结果不投票。本轮是本组首次评测这些完整冻结划分，不能证明所有基模型从未接触；ETH3D 不是隐藏测试。外部文献的评分口径也不用于跨表排名。

## 证据与未完成部分

- [正式协议](../external/PROTOCOL.md)、[完整九方法主表](../external/results/main_metrics.csv)、[室内外](../external/results/diode_domain_metrics.csv)、[配对统计](../external/results/paired_ablation.csv)、[分场景](../external/results/per_scene.csv)、[分支和无效值组](../external/results/attribution.csv)、[验证计数](../external/results/verification.csv)。
- 复查 603 个子批次哈希、2,225 张身份及有效像素数，主协议 20,025 行，额外 80 m 6,939 行，总计 26,964；没有缺失评分。ETH3D 最后一批于北京时间 12 月 10 日 04:34:57 封存，原盘无卡模式完成此次复核。曾发生固态 7z 按成员跳读失败；顺序流读并验证成员长度及哈希后原批次恢复，无评分缺件。
- 九张案例的正式密集缓存未在本轮工作区找到，已交选例索引、预测摘要和[绘图脚本](../external/results/plot_case.py)。未把示例或低分辨率输出冒充正式案例图，未补跑 GPU。已从原盘恢复 [正式批次模型计时](../external/results/model_runtime.csv)：覆盖 87 个批次、261 份模型日志和 6,675 次逐图记录。三模型累计逐图耗时 2.28 小时、累计加载 0.52 小时。ETH3D 的 H+ 逐图中位 16.67 秒，PyTorch 峰值保留显存 45.86 GiB。以上不是端到端墙钟或计费时长；实际扣费仍待账单核对，[原运行记录](../external/results/runtime.csv)保留小样本与封存时间。原图、真值、权重及稠密预测不入库。
