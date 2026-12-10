> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# 第四轮：Sintel 六段时序诊断

沿用首批 300 帧的封存预测（H+ 和 CoScale），在无卡机完成计算，未重跑模型或调整参数。光流与两个可见性掩膜共 882 份文件通过官方 ZIP 成员 CRC 校验。冻结细节见 [评测协议](TEMPORAL_CPU_PROTOCOL.txt)，运行程序见 [CPU 脚本](temporal_sintel_cpu.py)，逐对数据见 [CSV](frame_pairs.csv)。

以每段视频等权计算，沿共享可见轨迹的相邻帧对数深度误差变化（越低越好）从 **0.224923 降至 0.115117（−48.8%）**，六段中五段改善。主要收益来自 temple_3；做影响诊断时单独剔除该段，其余五段从 0.120567 降至 0.111938（−7.2%），不是新的主指标。alley_1 反而变差。

| 序列 | 轨迹数 | 有共享点的帧对 | 分支切换帧对 | H+ | CoScale |
|---|---:|---:|---:|---:|---:|
| alley_1 | 6720 | 49/49 | 1 | 0.036699 | 0.060961 |
| alley_2 | 6865 | 49/49 | 4 | 0.056653 | 0.034556 |
| cave_2 | 6322 | 49/49 | 6 | 0.103353 | 0.092708 |
| cave_4 | 6071 | 49/49 | 0 | 0.231335 | 0.204494 |
| temple_2 | 5375 | 49/49 | 7 | 0.174795 | 0.166968 |
| temple_3 | 1013 | 35/49 | 7 | 0.746705 | 0.131014 |

294 对相邻帧中有 25 对分支切换，其中 280 对帧有共享点；temple_3 的后 14 对无共享存活轨迹。不切换的帧对共 625,928 个共享点对，按点对等权为 0.089207→0.075984；切换帧对共 25,864 个点对，为 0.068071→0.209118。分组都是描述性结果，不能据此断言切换的因果效果。轨迹等权与点对等权是不同口径。

本试验用每段固定一次的真值逆深度校准作诊断，不是部署时的处理，也不是论文 Appendix F 的逐项复刻；它不改变此前无真值预测的距离评分。首批 300 帧 [静态结果](../holdout_300/RESULTS.md) 仍未过 5% 门槛，δ₁ 也下降，暂不建议替换 H+。全量 Sintel、NYU 与课程视频不包含在本结果中。

复跑时，在 `round4_eval` 根目录下把本目录的两份 Python 脚本放到与 `score.py`、`assets.py` 和 `stage_holdout.py` 同层，准备原封存预测与原真值清单。执行 `python -B stage_flow_pairs.py`，然后 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B temporal_sintel_cpu.py --out temporal_holdout_cpu.json`。报告和 CSV 不含原始图像、真值或预测图。
