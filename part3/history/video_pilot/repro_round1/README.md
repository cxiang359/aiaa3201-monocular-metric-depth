# 第一轮复跑手册

在 Linux x86-64 云实例内执行，工作目录为本目录。阶段一下载只需要 CPU；阶段二需要 CUDA GPU，本次用 RTX 4090（约 48 GB）；阶段三只需要 CPU。模型加载及 16 帧峰值见 [运行元数据](round1/inference_meta.json)。

## 1. 环境

已验证环境为 Ubuntu 24.04、Python 3.12.3、驱动 595.84；完整 Python 版本见 [environment.json](environment.json)。PyTorch wheel 编译的 CUDA 是 13.0，不能用 `nvidia-smi` 显示的驱动最高 CUDA 版本代替。

- `verified_wheels.json` 记录 54 个上游依赖的下载地址、大小和 SHA-256。将它们下载至 `wheels/`；它们不随仓库分发。
- 仓库内的 `wheels/depth_pro_2-0.1-py3-none-any.whl` 只有代码（33,349 字节），已带 Apple Software License 和 Model License。不包含模型权重；[上游源码](https://github.com/apple-aiml-research/ml-depth-pro-2)。
- 参照以下命令装在本目录独立环境中，不在宿主系统全局安装。没有 `ensurepip` 的精简镜像也可用。

```bash
python3 -m venv --without-pip .venv
python3 - <<'PY'
import hashlib,json
from pathlib import Path
items=json.loads(Path('verified_wheels.json').read_text())
for row in items:
    p=Path(row['path'])
    assert p.stat().st_size == row['size'],p
    with p.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha256'],p
p=Path('wheels/depth_pro_2-0.1-py3-none-any.whl')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='da9c1bf5bc33a238ba324b1c5f7099e61ad34c2f72f0950e60958144978a69c0'
PY
PYTHONPATH="$(find "$PWD/wheels" -name 'pip-*.whl' -print -quit)" .venv/bin/python -m pip install --no-index --find-links wheels pip
.venv/bin/python -m pip install --no-index --find-links wheels 'torch==2.9.1+cu130' 'torchvision==0.24.1+cu130' 'depth-pro-2==0.1'
.venv/bin/python -m pip check
```

## 2. 权重

使用 Apple 官方 Hugging Face 仓库的两个版本，及官方 H 配置 `hf_model/config.json`。可用 `python3 stage_hf_resume.py` 分段从官方读取并核对 SHA-256。若已有权重，直接按下面路径放置并校验：

| 路径 | 官方版本 | SHA-256 |
|---|---|---|
| `hf_weights/h.safetensors` | [DepthPro2-H @ 68426c7](https://huggingface.co/apple/DepthPro2-H/tree/68426c7) | `cfc532336019abd2128b04be2c2967175522e46de69222ef72b87c6675ee3b17` |
| `hf_weights/focal.safetensors` | [DepthPro2-focal @ 622659d](https://huggingface.co/apple/DepthPro2-focal/tree/622659d) | `8f567d1c97ff916137288668f6bd306ce2094da2e2b852b0e4539dbb139c8c86` |

```bash
ln -s ../hf_weights/h.safetensors hf_model/model.safetensors
```

## 3. 数据、推理与评分

`round1-fixed.json` 固定了三个 DynamicReplica v2 官方验证分片中的八个场景、前 16 帧、分组、标注比例以及 ZIP 成员索引。仅下载所需成员；数据服务器必须支持 HTTP Range。每 96 KiB 写一个可续传分段，拼好成员再校验长度和 CRC。不要把分片、RGB、真值或者预测缓存加入 Git。

```bash
.venv/bin/python -u round1_resumable.py stage       # CPU，官方数据源
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python -u round1_resumable.py infer
OPENBLAS_NUM_THREADS=2 .venv/bin/python -u round1_resumable.py score
```

实际运行输出到不入库的 `round1_fixed/`。下载失败时可重复运行 stage，优先复用缓存和已校验场景；infer 会跳过已有完成记录的场景。归档的 `round1/` 是本次实测结果（不含原始数组）。若单独重算评分，用新生成的 `round1_fixed/manifest.csv`，不要误用仅用于交付记录的清单，后者未附配对大文件。辅助模型不在当前复跑链路内，因为真值上限未达到 5% 门槛。8 帧排障代码和指标另留作参考，不属于这八个场景。

Apple 代码许可和权重许可分别以随包 [代码许可](APPLE_CODE_LICENSE.txt)、[模型许可](APPLE_MODEL_LICENSE.txt) 和 [Notice](APPLE_MODEL_NOTICE.txt) 为准；DynamicReplica 需遵循数据发布方的使用条件。
