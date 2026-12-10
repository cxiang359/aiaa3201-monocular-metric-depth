> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# 第四轮 NYU：耗时与显存复核

在原实验盘的无卡模式下复核，未重新推理、未改冻结配置、未重跑精度评测。三份正式日志各对应 654 张唯一 RGB，全部是有效新推理，缓存命中、缺失、重复、额外 ID 和无效测量均为 0。

## 可直接引用的数据

原 GPU 启动日志：NVIDIA GeForce RTX 4090（49140 MiB），驱动 595.84，PyTorch 2.9.1+cu130，CUDA 13.0。源 RGB 640×480，配置的 resolution_level 均为 9；模型内部预处理后的张量尺寸未在本批日志中记录，不等同于源图尺寸。

| 模型 | 精度 | 有效张数 | 中位数 ms | 均值 ms | P90 ms | 峰值保留显存 GiB | 加载秒数 |
|---|---|---:|---:|---:|---:|---:|---:|
| H+ | bf16 | 654 | 45.95 | 47.69 | 47.30 | 6.035 | 34.32 |
| MoGe-2-L | fp16 | 654 | 57.12 | 58.95 | 57.68 | 3.203 | 6.97 |
| MetricAnything Student-PointMap | fp16 | 654 | 57.13 | 58.88 | 57.80 | 3.203 | 7.08 |

逐图计时按 `run_gpu.py`：RGB 解码之后开始，包含输入转换、模型推理、GPU 同步、输出转换和有效性检查；不含加载、读图、写缓存、融合和评分。统计含每个模型首次调用，不额外去掉首图。P90 在排序样本的 0.9×(n−1) 位置线性插值。显存是 PyTorch `max_memory_reserved`，不是进程总占用。模型精度按各自冻结配置，并非统一精度的模型横评。

正式批次 `execute_gpu_completion_20261208.sh` 以 `staged_nyu/rgb` 调用 `infer_rgb.py`，输出 `gpu_completion_20261208_nyu`；同名启动日志记载 NYU 段北京时间 2026-12-08 19:13:47 开始、19:21:11 就绪，shell `real` 为 **444.359 秒（7 分 24.359 秒）**。这包含三模型分批推理、加载、融合和 I/O，不含后续 CPU 评分。即使除以 654，也只是该批吞吐摊销，不是单图请求延迟。

## 完整 CoScale 是否要补测

**本次不建议租 GPU。** 日志已经足够补逐模型效率及整批墙钟；在第四轮原目录的运行日志、启动脚本及现有运行时间记录中，未找到同硬件、同一批 RGB、同计时边界的 H+ 和完整 CoScale 单图对照。不能把三个模型的耗时中位数或显存峰值相加当成 CoScale 实测。

若组内明确要求该行，再批准 GPU 小样本补测。先固定同一小批（例如 30 张）NYU RGB、同款 GPU、冻结配置和正式模型驻留/执行方式，分别预热 H+ 和 CoScale。关闭预测缓存，从 RGB 已读入到最终深度返回同步计时，CoScale 必须覆盖三次推理与融合；冷启动/加载单列。显存在相同边界统计，若跨多个子进程须覆盖所有相关进程并注明口径。只对照效率，不重跑精度。

## 日志位置与核验

以下路径相对于原云盘 `round4_eval/`。原始日志未改；三份副本连同清单和配置保存在同一云盘的独立审计目录。

- **H+**：`gpu_completion_20261208_nyu/cache/91dd4527fd3f01e9a9d76ba7d79916b76f5c54bdb3c51b3b5c1745586e41476a/hplus/2f1fcf8b/bc28139b308b99ae9a46942a5a4022f777ed9b8b5ab0d2d179a88e1f6cbca7b3/run.json`；SHA-256 `57b5397ea218870fad587de64adfac40c495d19f394aa34ed0f3db650154b9c1`。
- **MoGe-2-L**：`gpu_completion_20261208_nyu/cache/91dd4527fd3f01e9a9d76ba7d79916b76f5c54bdb3c51b3b5c1745586e41476a/moge/2f1fcf8b/55ab52509bec127698e9c2a20a159df1ae18eb508fd99f0211a170806645169c/run.json`；SHA-256 `da951ec70ea3b2c50ee7a6b267b51d77aec1ee507e3613e63b83e549d7ae9d04`。
- **MetricAnything Student-PointMap**：`gpu_completion_20261208_nyu/cache/91dd4527fd3f01e9a9d76ba7d79916b76f5c54bdb3c51b3b5c1745586e41476a/student/2f1fcf8b/b79880e355820c1a9be9c3f5f53730868f2d3f89d2a4424ef3be90926bcda27c/run.json`；SHA-256 `678a1c1db5132b4b808132cd6682388bebf000b1fd688652b9a02828553c566d`。

- RGB 清单 `staged_nyu/rgb_manifest.csv` SHA-256：`4d658e81459b0a4181b044f454bdcb91a91fe70d93bc20d82727fcdc4b95b1e6`。逐文件校验 654 张；清单顺序与按文件名排序一致。按 `infer_rgb.py` 的 0 起点 staging 编号回映原样本 ID，重算批次 RGB 组哈希 `91dd4527fd3f01e9a9d76ba7d79916b76f5c54bdb3c51b3b5c1745586e41476a`，与三份日志目录一致。
- `frozen_config.json` SHA-256：`cb4c90549770b180374f832746b37c09cfdbe7c1d1612f7cfd5b487b49eebc9c`；`run_gpu.py` SHA-256：`2f1fcf8bca9bfb34c8c17bf686e968a71c3bc6220ae733de7253c169c186ed70`。三个日志的完整 config 均与冻结配置一致；Student 虽写作 `config.model=moge`，但其固定 revision 及权重哈希与 MoGe-2-L 不同。
- 复现：在原盘执行 `python3 summarize_nyu_runtime.py /path/to/round4_eval`，输出校验摘要及每个模型一行 JSON。可选第二个参数为尚不存在的日志副本目录。汇总结果见 [model_runtime.csv](model_runtime.csv)。

## 来源

本页、汇总表及复核脚本来自 [Sherry 第四轮 NYU 效率复核](https://github.com/starryxiang/sherry/tree/d0e74ec2ab5bb3cddba3017af110655ad477bd47/261207/round4_eval/nyu_efficiency)。
