# GeoAnchor（阶段 1，模式 V）

冻结 Depth Pro 2-H，在它的输出上训练一个小的焦距模块，只改每段视频 / 每张图的一个焦距。设计见 `part3/geofocal-fusion-plan.md`，代码规划见 `CODE_PLAN.md`，预设见 `PREREG_stage1.md`。

## 服务器路径

cv-a6000 的 home 在共享盘 `/data/disk2`（几乎满），所有产物放 `/data/disk1/scratch/jzhao469/geoanchor`（`paths.py`，可用 `GA_ROOT` 覆盖）：

```
manifests/{train,dev,test}.json   dp2_raw/<clip>.npz   geo/<clip>.npz   store/<split>.pt
ft_cache/   runs/<run>/{best.pt, calib.json, eval_<split>.json}   runs/ft_head/
```

训练数据 `~/p3_data/arkit_train` 是指向 scratch 的符号链接。

## 命令（在 `~/p3_gap` 下，env 为 `~/p3_gap/env`）

```bash
python code/part3/geoanchor/data/fetch_arkit_train.py --out /data/disk1/scratch/jzhao469/arkit_train --n 480
python code/part3/geoanchor/data/make_manifest.py
bash launch.sh ga_inf /data/disk1/scratch/jzhao469/geoanchor/run_infer.sh   # dev/test（复用 E2/E3v 缓存）、NYU、train
bash launch.sh ga_pipe code/part3/geoanchor/scripts/pipeline.sh               # 几何特征 → store → 训练 → 标定 → 评测 → 消融
python code/part3/geoanchor/baselines/ft_focal_head.py cache
python code/part3/geoanchor/baselines/ft_focal_head.py train
python code/part3/geoanchor/baselines/ft_focal_head.py predict --split dev test nyu
python code/part3/geoanchor/run_eval.py --run min_s0 --split test    # 有 ft 结果后重跑即可加入 ft 一列
```

## 检查

- `tests/test_core.py`：零初始化与 DP2 逐位相等、回退返回 DP2 焦距本身、最小二乘层与 ZoomAnchor 一致、梯度、内参换算（8 项全过）；
- `tests/check_geo_regression.py`：由存储的投票重算的 R0 焦距与检查 3 的冻结结果一致（dev 69 段，0 个不一致）；
- 新的 DP2 推理与 E3v 缓存逆深度逐位相同；NYU 焦距与 E7 缓存逐位相同；
- `ft_focal_head.py predict --original`：未微调的头复现 DP2 的测试集焦距（54 段，最大相对差 0）。
