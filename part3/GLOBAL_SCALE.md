# Part 3：尺度校准与应用

2026-11-14 已完成本地尺度校准实验和应用 Demo。

- [整体方案（执行前固定）](PLAN.md)
- [实际结果与中文解释](metric_scale_calibration/ANALYSIS.md)
- [代码、目录与复现说明](metric_scale_calibration/README.md)
- [完整图文报告](metric_scale_calibration/results/nyu_global_scale_v1/REPORT.md)
- [独立核验记录](metric_scale_calibration/results/nyu_global_scale_v1/verification.json)

795 张开发图确定全局倍率 0.9699299993；654 张测试图 AbsRel 从 0.110923 降到 0.103204，相对降低 6.96%。403 张改善、251 张退化，结果同时保留正例与失败分析。

本部分的应用录像与 ZIP 只包含尺度校准 Demo；小组最终 depth_results.zip 仍需整合组员指定视频输出。原始 Part 2A baseline 未覆盖。本仓库发布代码与精简结果；录像、ZIP 和原始缓存保留本地。

## 第二轮：场景分离的方法选择

新目录为 round2_calibration_refinement，保留第一轮不变。比较4种校准×3种细化共12个开发候选，拟合/验证场景无重叠。第二轮组合测试AbsRel为0.101071，比第一轮再降低2.07%，但引导滤波降低了固定诊断边缘F1，报告同时解释这一取舍。

- [第二轮方案](round2_calibration_refinement/PLAN.md)
- [实际结果与负结果分析](round2_calibration_refinement/ANALYSIS.md)
- [完整图片报告](round2_calibration_refinement/results/round2_v1/REPORT.md)
- [代码与运行说明](round2_calibration_refinement/README.md)
