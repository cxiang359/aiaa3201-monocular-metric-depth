# AIAA 3201 · Monocular Metric Depth & Video Consistency

本分支 `part1a-2a`：Part 1A 双目、Part 2A 单图度量深度、两轮 Part 3 尺度校准，以及审查补充证据。组员的 Part 1B/2B 在独立分支，尚未合并。

## 从这里开始

| 内容 | 入口 | 当前结果 |
|---|---|---|
| Part 1A · StereoSGBM | [方法与复现](part1/classical_stereo/README.md) · [分析](part1/classical_stereo/ANALYSIS.md) | 15 场景，MAE 1.9743 px，覆盖率 75.98% |
| Part 2A · UniDepthV2 | [方法与复现](part2/metric_depth/README.md) · [分析](part2/metric_depth/ANALYSIS.md) | CPU FP32 AbsRel 0.110923；H100 FP16 0.110800 |
| GPU 分辨率与资源 | [运行说明](part2/metric_depth/gpu_experiments/README.md) · [实验报告](part2/metric_depth/results/nyu_gpu_resolution_v1/REPORT.md) | 四档开发验证选择 level 0；测试 infer 11.332 ms |
| Part 3 第一轮 | [说明](part3/metric_scale_calibration/README.md) · [报告](part3/metric_scale_calibration/results/nyu_global_scale_v1/REPORT.md) | CPU 全局尺度：AbsRel 0.103204 |
| Part 3 第二轮 | [说明](part3/round2_calibration_refinement/README.md) · [报告](part3/round2_calibration_refinement/results/round2_v1/REPORT.md) | CPU 组合：AbsRel 0.101071，但边缘 F1 退化 |
| 11 项审查处理 | [处理报告](report/audit/README.md) | 补充统计、90 组双目消融、15 图完整置信诊断 |

GPU 同设置全局校准后 AbsRel 0.103119。CPU/GPU 精度和软件环境不同，结果分别报告；不能混用旧第二轮参数或据不同设置做效率排名。11 项均有处理记录，不等于所有模型局限均被消除；组员同条件效率、镜面独立物理真值和全量 GPU 完整置信图尚未完成。

## 目录

```text
part1/classical_stereo/             # A 模块：源码、配置、原始 baseline 小型结果
part2/metric_depth/                 # A 模块：源码、CPU baseline、GPU 工具与精简结果
part3/metric_scale_calibration/     # 第一轮：全局尺度 + 应用
part3/round2_calibration_refinement/# 第二轮：场景分离验证与受控消融
report/audit/                      # 审查报告、补充脚本、统计及精选图
scripts/                           # 精简发布包核查工具
configs/                           # 本地路径模板
```

模块内的 `results/` 保存对应实验，跨模块审查只集中在 `report/audit/`，不在根目录重复堆放。现有 `data/` 和 `results/` 为原项目公共占位目录。B 分支合并时保留其 `part1/mono_baseline/`、`part2/video_depth/`，不移动或覆盖组员内容。

## 复现与验证

按各模块 README 准备数据、固定版本权重和依赖，再运行对应脚本。仓库仅含精简结果：正式 CSV、冻结参数、校验记录、精选 PNG，不包含原始预测缓存。单元测试不需要 GPU 权重推理；完整独立重算需要数据和对应完整缓存。

```bash
python scripts/verify_publication.py
```

发布范围与结果来源见 [PUBLICATION.md](PUBLICATION.md)。数据集、权重、vendor、环境、完整 NPY/NPZ、视频、离线压缩包和内嵌图片 HTML 不进入 Git。许可与引用见 [Part 2A 参考文献](part2/metric_depth/REFERENCES.bib)。
