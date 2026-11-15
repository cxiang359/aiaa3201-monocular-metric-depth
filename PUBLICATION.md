# Publication scope · 2026-11-15

本分支保留原 Part 1A/2A baseline 文件，加入两轮 Part 3、HPC 实验和审查补充。没有合并 main 或组员分支，没有改写历史提交。

- 模块各自保存代码、配置与小型结果；跨模块报告统一在 report/audit。
- GPU 源文件与 HPC 已冻结版本保持字节一致；原始 CPU baseline 源文件和正式分数不变。
- 两轮 Part 3 代码支持原本地布局及 part2/metric_depth 嵌套布局；审查补充工具只调整发布目录路径。
- HPC 的 per-image metadata.csv 是原 samples JSON 的字段合并，含完整 K 与置信分位数。它不是全量 confidence map。
- 不上传数据、权重、vendor、完整原始预测、虚拟环境、打包 ZIP、视频或内嵌 HTML。report/audit/full_outputs 的 15 个原始 NPZ 留在本地。
- 历史 verification.json 描述原完整运行的核验范围；精简发布包缺少原始缓存，不能假装能直接复算全部像素。
- 报告保留负结果：高分辨率未胜出、光照预处理没有全面提升、第二轮边缘退化，以及镜面物理真值未证实。

源模型 UniDepthV2 及示例数据沿用其提供方许可和引用要求。权重和数据请从原提供方获取，不能把本仓库视作它们的重新授权。
