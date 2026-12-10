# Sherry 261207 第二轮 · CPU 复测

本目录是 [任务书](../TASK_ROUND2_CPU.md) 的实验交付。使用 124 张已缓存开发图，不进行 GPU 推理、训练、正式留出测试或课程平台提交。无卡模式使用 Linux、Python 3.12、NumPy 2.5.5、Pillow 13.0；不需要 torch、SciPy、模型下载或权重。运行时间与内存由 run_info.json 记录。

## 数据与目录

- 本目录与原来的 repro/、manifest.csv、per_image.csv 位于同一 261207 根目录下。
- 设置 DATA 为原云盘上次运行根。需要 DATA/cache/{hplus,moge,student}（各含 124 份 NPZ 及 run.json）、DATA/expanded/screen_rgb 和 DATA/expanded/data/depth.zip。注意初筛 ZIP 不包含扩展图。
- 模型配置和权重签名锁定在 pinned_configs.json；逐文件验证编号、尺寸、RGB SHA-256、模型配置 SHA-256、焦距与掩码。缓存只读，输出写到独立目录。不会访问正式留出族。原 RGB、真实深度、模型权重、原始预测和可视化图均不进 Git。
- 折内只用训练族的标签评选三个预先规定的阈值配置；所选配置应用验证族时不读取验证真值。不是完全无监督训练，只是单图预测及选择/回退不读任何真值。训练排序：序列等权 AbsRel、δ₁ 降序、RMSE、配置名。

## 从 261207 根复跑

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
DATA="$HOME/sherry-261207"
OUT="$PWD/round2-output"
python repro/pilot_cpu.py selftest
python repro/fusion.py
python round2_cpu/test_repair.py
python round2_cpu/test_pipeline.py
python round2_cpu/table_audit.py . --out "$OUT/round1_csv_audit.json"
args=(--map manifest.csv --cache "$DATA/cache" --rgb "$DATA/expanded/screen_rgb" --repro repro --locked-configs round2_cpu/pinned_configs.json --require-no-gpu)
python round2_cpu/run_round2.py audit "${args[@]}" --out "$OUT/audit"
python round2_cpu/run_round2.py predict-hashes "${args[@]}" --out "$OUT/pred"
python round2_cpu/run_round2.py score "${args[@]}" --out "$OUT/results" --depth "$DATA/expanded/data/depth.zip" --verify-predictions "$OUT/pred/prediction_hashes.csv" --previous-per-image per_image.csv
(cd "$OUT" && python -u "$OLDPWD/round2_cpu/analyze.py")
python round2_cpu/make_cases.py --experiment "$DATA" --results "$OUT/results" --repro repro --method E7_direct --figures "$OUT/figures"
~~~

预测哈希阶段不接收真值路径，在评分阶段重新生成同一预测并逐项比对。敏感性并列展示 100、200、500 m；在各敏感性表中预测和真值应用同一上限且沿用主分析选择的各折配置，不扫描替代口径选赢家。主表固定 1000 m。模型自带掩码用于修复的可靠性检查，不用于删掉最终评分像素。汇总按逐图等权、按序列等权、按场景族等权分别列出。去除单族是诊断，不改变主样本或折内配置。

[报告](REPORT.md) 是判定入口。summary.csv、per_image.csv、per_family.csv 是折外结果；folds.json、training_search.csv 是划分与选择记录；cache_audit.csv、baseline_checks.csv、error_breakdown.csv、cap_sensitivity.csv 是审计；bootstrap.csv 是场景族配对区间；case_index.csv 对应留在原盘的图。run_info.json 保存执行时间、峰值内存与阈值。预测哈希保留在实际工作盘。
