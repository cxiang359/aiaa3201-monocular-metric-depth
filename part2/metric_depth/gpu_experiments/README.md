# GPU 分辨率与资源实验

固定 UniDepthV2 ViT-S，四档开发验证选分辨率，再用同设置开发预测拟合全局尺度。结果见 [HPC 报告](../results/nyu_gpu_resolution_v1/REPORT.md)。数据、权重和原始浮点预测不发布。

## 从仓库运行

先按照上级 Part 2A README 准备 `metric_depth/data`、`metric_depth/weights` 和固定版本 `metric_depth/vendor/UniDepth`。GPU 环境依赖见 requirements-gpu.txt。所有命令在本目录执行。

```bash
python -m unittest -v test_gpu_experiments
python gpu_experiments.py check --device cpu
# 以下只在获配 GPU 的计算节点执行
python gpu_experiments.py smoke --level default --limit 2 --output results/smoke
bash run_gpu.sh
```

HKUST(GZ) HPC3 可运行 `bash setup_hpc3_env.sh` 创建本目录 env，再由 `sbatch slurm_hpc3.sh` 提交。队列和资源限制以学校最新说明为准，勿在登录节点运行模型。Slurm 文件只使用调度器分配的 GPU。

此前上传服务器的是展开成单目录的离线包，源码与本目录 GPU 工具一致；离线包的数据/权重在包根目录，而仓库布局默认使用本模块上级 metric_depth 的 data/weights/vendor。不要混用两种布局。代码支持 --data、--weights、--upstream 显式覆盖。

## 发布结果的范围

逐图指标保存在 metrics.csv；每图完整 K、置信分位数和其他原记录字段集中在 metadata.csv。原始预测、samples JSON 未上传。既有 verification.json 是 HPC 对完整缓存的通过记录；本仓库的精简结果不足以直接重跑像素级核验，须先运行完整流程或恢复原缓存。复现实验应使用新输出目录，不能覆盖已冻结结果。
