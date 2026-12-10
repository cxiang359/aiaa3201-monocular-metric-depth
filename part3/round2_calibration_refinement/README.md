# Part 3 第二轮：校准方法与 RGB 引导细化

本目录与第一轮 metric_scale_calibration 并列，保留第一轮代码、倍率与结果不变。先阅读 [固定方案](PLAN.md)。

## 思路

复用795张官方开发图预测，按场景划分拟合/验证；比较4种校准×3种细化共12候选，只由验证AbsRel选择一个方法。之后用全部795张重拟合所选校准，冻结，再对654张测试图做最终开关消融。没有重新训练基础模型。

全局倍率基于采样AbsRel的加权中位数；affine优化两个参数。RGB引导细化是局部线性guided filter与输入深度0.5混合，可能过度平滑或复制纹理，未预设会被选中。详情与参数在 PLAN.md / config.json。

## 运行

在本目录打开终端。要求第一轮795张开发预测和Part 2A的654张测试预测、原数据及依赖已经完整存在。本机已经具备；只克隆GitHub不包含这些大型预测。

```powershell
python -m unittest -v test_round2
python -u round2.py all
python -u verify_round2.py
```

也可以分别执行 `round2.py prepare`、`select`、`evaluate`、`report`。默认输出为 results/round2_v1。已冻结的方法不会重新选参，源代码或配置变化时应使用新目录。独立核验验证选定候选及最终各行指标、划分和来源。

## 结果与发布

输出包含场景划分、全部开发验证候选、唯一冻结方法、5行测试消融、逐图表、真实案例图、固定米制应用前后PNG、中文图片内嵌报告及独立核验。边缘F1为自定义固定诊断，不是官方分数，不用于选择方法。

GitHub 正式报告是 results/round2_v1/REPORT.md，内嵌 HTML 留在本地。最终方法即使未超过第一轮也如实保留，不在测试集上换候选。选题已受第一轮测试观察启发，因此如实定位为探索性实验，不宣称盲测。

参考：[Guided Image Filtering, ECCV 2010](https://people.csail.mit.edu/kaiming/eccv10/index.html)。保留源数据/模型引用及第一轮来源。当前只在本地执行，不自动修改GitHub。
