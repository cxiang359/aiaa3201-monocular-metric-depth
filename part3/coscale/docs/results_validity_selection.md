> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# 第四轮补充诊断：整图切换的代价

范围仅限原 300 张独立 Sintel Final 留出图。沿用原预测和评分，不重跑、不调参、不改变 CoScale 的主方法地位，也不代表全量 Sintel 或 NYU 的表现。

## 结果

CoScale-SV 在 94/300 帧把 CoScale-S 的尺度校准后主图换成 Student 点图；其他 206 帧的两个方法输出相同。下表是这 94 帧的逐图等权配对差（CoScale-SV 减 CoScale-S），不是整套 300 张的序列等权主表。

| 评分口径 | AbsRel 差（↓） | δ₁ 差（百分点，↑） | 平均逐图 RMSE 差（m，↓） |
|---|---:|---:|---:|
| 主表，1,000 m | +0.035845 | −9.06 | −19.82 |
| 联合截断，100 m | +0.093296 | −9.01 | +0.606 |
| 联合截断，200 m | +0.105125 | −9.84 | +4.145 |
| 联合截断，500 m | +0.097121 | −9.08 | +13.169 |

整图切换在 1,000 m 主口径降低了 RMSE，但同组的相对误差和阈值准确率都变差。在三种较短的联合截断口径下，三项指标都变差。不能把降低的长程 RMSE 解释为整体精度提升，也不能据此在本轮改规则或挑选替代主方法。

## 复核方法

[分支表](holdout_readout.csv) 中有 94 行标记为 Student；[比较器](../comparators.py) 在未切换时令 CoScale-S、CoScale-SV 使用同一个数组。对各评分口径，取 [评分表](summary.csv) 内 `image_id` 等权行的 CoScale-SV−CoScale-S，再乘以 300/94。该等式依赖两个方法在该口径均覆盖全部 300 张；已核对。δ₁ 的比例差乘 100 得百分点。原 [300 张报告](RESULTS.md) 保持不变。
