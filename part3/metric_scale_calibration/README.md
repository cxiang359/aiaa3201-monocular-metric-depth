# Part 3：Metric Scale Calibration

2026-11-15 GPU 补充：H100 官方 FP16 autocast、level 0 下重新用 795 张开发图拟合尺度 s=0.9699093565，654 张测试 AbsRel 从 0.110800 降至 0.103119，403 图改善、251 图变差。该运行与下面旧 CPU FP32 实验分别保留，见[HPC 报告](../../part2/metric_depth/results/nyu_gpu_resolution_v1/REPORT.md)及[审查补充](../../report/audit/README.md)。旧第二轮 affine/filter 不能直接称为新 GPU 设置的结果。

完整方案先阅读 [../PLAN.md](../PLAN.md)。本目录对 Part 2A 官方 UniDepthV2 的米制深度做一个开发集拟合的统一倍率校准，不改原模型。

## 固定方法

795 张官方 trainNdxs 图像：每张在课程有效区域计算 `median(GT / raw_prediction)`，再取这些逐图倍率的中位数，得到唯一的 s。整个拟合不读取测试 GT、测试指标或案例来选倍率。测试时所有 654 张图片统一应用 s，然后按原课程协议 clip 和评分。baseline 即 s=1，是最基本的开关消融。

这不是每图尺度对齐；校准后方法使用了 NYU 开发标签，不再称为未经适配的 zero-shot 模型。不能保证提高所有指标或每张图片。

## 本机运行

在本目录打开 PowerShell。脚本自动识别 `../../part2/` 或仓库布局 `../../part2/metric_depth/`，复用该模块已准备好的依赖、官方源码、数据和权重。

还需要 Part 2A 的完整 654 张原始测试预测和 samples 记录。它们未随 GitHub 上传；本机已经具备，新电脑应先按 Part 2A README 生成完整 baseline。只克隆代码无法直接做原始预测复核。固定配置与拟合前的代码签名见 logs/preregistration.json。

```powershell
python -m unittest -v test_calibration
```

开发集推理使用原 Part 2A 程序，以下本机扁平布局命令不会修改旧测试结果：

```powershell
python -u ../../part2/run_part2.py --split train --device cpu --threads 8 --resolution-level 0 --output cache/nyu_train_vits
```

仓库嵌套布局则将程序路径换为 `../../part2/metric_depth/run_part2.py`。如果缓存已存在，保持同一参数并添加 `--resume`。首次推理需该 Part 2A 环境和资产已经准备完成。

795 张完整完成后：

```powershell
python -u calibrate.py all
python -u verify_calibration.py
```

也可单独执行 `calibrate.py fit`、`calibrate.py evaluate`、`calibrate.py report`。配置、源文件和开发运行签名在倍率冻结时记录；改变后使用新实验目录，不覆盖旧校准。`--output`、`--data`、`--train`、`--baseline` 支持自定义路径。一键运行见 `run_all.ps1`。

## 输出

默认正式结果目录：`results/nyu_global_scale_v1/`。

- `calibration.json`：冻结倍率、规则、完整拟合 ID、来源和代码签名。
- `fit_per_image.csv`：795 张图的倍率估计与预测 hash。
- `comparison.csv`：s=1 与 s=拟合值的对照。
- `per_image_comparison.csv`：654 张逐图指标和变化。
- `summary.json`：平均分、改善/退化数量及额外计算时间。
- `figures/`：固定案例、变化极值案例、倍率分布、逐图变化图。
- `demo/`：固定 2m 阈值与 1m 过渡的背景虚化图片，和静态图片应用录制 MP4。
- `REPORT.md`、`REPORT.html`：中文分析；HTML 图片内嵌可离线查看。
- `verification.json`：独立重算倍率、全部指标、应用像素及媒体解码。
- `depth_demo_part3.zip`：仅本部分应用，尚需与组员指定视频输出整合成最终提交包。

原始 baseline 不覆盖，校准深度按需确定性生成，不再复制 654 个 NPY。cache/ 中 795 个开发预测及依赖、权重、数据不上传。

## 应用与计时限制

Demo 两边共用原 RGB、Gaussian sigma=12px 与 alpha=clip((depth−2m)/1m,0,1)，不做逐图归一化，也不用真值决定参数。效果差异不能替代准确性评价，简单混合可能有边缘渗色。

额外计算时间只测 CPU 倍率乘法，不包括校验、读写、模型和图像生成。原模型推理速度引用同机 Part 2A 历史记录；开发推理的时间另外保存在缓存中，不混成一次同时间测量的速度排名。GPU 显存 N/A。

模型/数据/引用沿用 Part 2A 的 REFERENCES.bib 和来源清单。当前方案中的测试案例在选题前已被查看，如实定位为课程探索，参数仍只由开发数据确定。
