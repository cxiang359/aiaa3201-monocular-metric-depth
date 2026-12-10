# 第三轮 CPU 复跑说明

本轮只做缓存后处理，不跑 GPU 推理。需要 Python 3、NumPy、Pillow 和三套已有预测缓存。开发数据限定为 124 张匿名编号 RGB、17 个序列、7 个开发场景族；不要访问 alley、cave、temple，旧缓存和前两轮目录只读。

## 输入目录与命令

BASE 指向原云盘的实验根目录（本次为 `~/sherry-261207`），需要 `cache/{hplus,moge,student}`、`expanded/screen_map.csv`、`expanded/screen_rgb`、`expanded/data/depth.zip`。R2 指向第二轮工作目录，包含 `repro/{fusion.py,pilot_cpu.py}`、`round2_cpu/{run_round2.py,repair.py,pinned_configs.json}` 和 `results/{folds.json,cache_audit.csv,per_image.csv}`。只从仓库复建时，可在独立目录建立三个软链接：`repro` → `261207/repro`，`round2_cpu` 和 `results` → `261207/round2_cpu`。旧数据和缓存不随代码分发。

```bash
BASE="$HOME/sherry-261207"
R2="$BASE/round2-exec-20261207"
PY="$HOME/sherry-261205-offline/.venv_hf/bin/python"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PY" round3.py selftest --round2 "$R2"
args=(--round2 "$R2" --map "$BASE/expanded/screen_map.csv" --cache "$BASE/cache" --rgb "$BASE/expanded/screen_rgb")
for phase in replica full; do
  "$PY" round3.py predict "${args[@]}" --phase "$phase" --out "$phase"
  "$PY" round3.py score "${args[@]}" --phase "$phase" --out "$phase" --depth "$BASE/expanded/data/depth.zip"
done
"$PY" cases.py "${args[@]}" --depth "$BASE/expanded/data/depth.zip" --results full --out figures --method E12c
```

## 口径和产物

- `replica` 用二轮冻结的各折配置复现，不以旧分数调参；`full` 另测预先写定的新候选。新候选的 E10 基础参数固定，防止外折不小心引用由该族真值间接选出来的二轮配置。预测函数不读真值、真实内参、评分掩码、场景名、旧分数；评分前先输出 little-endian float64 数组的 SHA-256，评分时复生成核对。E15 每隔离一族，只用另六族挑选已封存的规则；`selected_method` 指向原候选及其哈希。
- 主口径是 0.001–1000 m，先修复再截断，和二轮共用真值掩码。敏感性里 `joint` 同时变更可评分真值范围和预测截断；`fixed_truth_100m` 固定真值像素，只改预测截断。δ₁ 严格小于 1.25；RMSE 是分组后的逐图 RMSE，不是跨图汇总像素再开方。
- 分支审计里的“修好／改坏”指跨过 δ₁ 阈值；误差增加和减少是被改像素的相对误差总量，不是全图平均值。案例 PNG、原始数据和预测缓存仅留云盘。耗时和内存看 `run_info.json`。
- 除原始基线 CSV 核验外，`decision.py` 检查复现分数及独立复算哈希，与 `finish.sh` 组合生成验收表。它们按保存盘里的 `replica`、`replica_clean`、`full` 分目录布局运行。

## 单张预测：固定参考，不做课程正式评测

```bash
"$PY" apply_one.py --round2 "$R2" --config config_simple.json \
  --hplus "$BASE/cache/hplus/0000.npz" --student "$BASE/cache/student/0000.npz" \
  --out simple_0000.npy
```

用 `config_e12c_fixed.json` 比较固定三模型对照时，再多传一个 `--moge "$BASE/cache/moge/0000.npz"`。两种入口均实测验证 0000 的 SHA-256 与预先封存一致；不会读取真值。正式独立验证本轮未启动。
