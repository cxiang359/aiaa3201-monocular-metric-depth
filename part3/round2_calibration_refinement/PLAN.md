# 第二轮：开发集选择校准方法与 RGB 引导细化

第一轮结果保留在 ../metric_scale_calibration，不覆盖。第二轮复用其 795 张开发预测和 Part 2A 的 654 张测试预测，不重新训练或改变原模型。

## 预先固定的实验规则

1. 只在官方 NYU trainNdxs 的 795 张图片内进行方法选择。读取 scenes 字段，按场景名 SHA-256 的固定排序划分：约 20% 场景用于 validation，其余场景用于 fitting。图像数随场景大小变化，不强行让同一场景跨两侧。
2. 四种校准：identity；第一轮同规则 median-of-image-medians；直接针对采样像素未裁剪 AbsRel 的全局倍率；尺度＋偏移 affine，最小化采样像素在课程预测裁剪范围内的逐图等权 AbsRel。
3. 拟合采样固定为课程裁剪区域每 16 个像素取一个，减少优化开销；每张图权重相同。验证和测试均使用完整分辨率、全部有效评价像素。AbsRel 倍率用加权中位数精确解采样的未裁剪目标，不宣称为完整带裁剪课程损失的最优解。
4. affine 使用 scipy Powell，固定 a∈[0.5,1.5]、b∈[-0.5,0.5]m、maxiter=30、xtol=1e-5、ftol=1e-7，初始化为采样 AbsRel 倍率和零偏移，不追加测试后试验。
5. 每种校准分别配三种细化：无；灰度 RGB guided filter，radius=4、epsilon=0.001；radius=8、epsilon=0.01。两种滤波都将引导结果与原深度按 0.5 混合，正数截断只防非正值，评价时再 clip 到[0.001,10]。总计12个预设候选。
6. Guided filter 依据 Guided Image Filtering 的局部线性模型实现，使用归一化 RGB 灰度引导，不下载或改变基础模型。可能复制纹理/损伤边缘，结果必须受控验证。
7. 使用 validation 的完整逐图等权 AbsRel 选唯一候选；近似同分（1e-6 内）优先无需滤波及参数更少者，然后固定候选顺序。RMSE、δ1、固定阈值边缘 F1 和耗时用于描述，不再用测试集挑选。
8. 候选选定后，用同一拟合规则在全部795张开发图重拟合该校准方法，冻结最终参数和来源hash，然后才读取测试真值作最终对照。
9. 测试表为 raw、第一轮、第二轮仅校准、第二轮仅细化、第二轮组合；保持同一输入、crop、有效GT、480×640、逐图等权汇总。即使候选退化也保留，不修改配置找测试最优。
10. 边缘诊断定义：深度相邻像素差值>0.2m，course mask 内部，2px容忍的precision/recall/F1。只是固定的补充诊断，不是课程官方边缘排名，不用于选参。
11. 所有实验选择已查看过第一轮测试结果之后发生，如实说明探索性评估，不宣称未接触测试的盲测。第一轮主结论不变。

## 输出与完成标准

- scene_split.json：完整场景/图像划分及不重叠检查。
- fitting_parameters.json、validation_candidates.csv、validation_per_image.csv：12候选及开发验证表现。
- frozen_method.json：唯一候选、全部开发图重拟合的参数、预先配置/源代码/输入hash。
- test_comparison.csv、test_per_image.csv、summary.json：最终5行开关消融和逐图变化。
- REPORT.md/HTML、figures/、demo/：真实正负案例及固定米制虚化效果，不宣称滤波必然改善边界。
- verification.json：独立复算选定候选验证表现、测试各行指标、来源和划分检查，图片解码。
- test_round2.py：加权倍率、尺度偏移、guided滤波与无数据泄漏划分的已知答案测试。

整个过程只写本目录；大型预测、数据和权重复用现有本地资产。先完成本地，不自动修改 GitHub。
