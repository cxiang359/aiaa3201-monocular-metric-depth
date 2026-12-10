> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# Round 5 正式评测协议：单图米制光轴深度

冻结状态：本文件锁定评测范围、模型和指标。正式推理和评分尚未开始；真实批次、抽样配准叠图和断点续跑的验收不等同于本次冻结。未通过验收不得进入正式评分。

## 输入与版本
- 任务 `2667276b0ceafce2f45cfa29bb980132499cb7db`；Round 4 冻结基线 `5d0364c5d5cd6f554470b354647cfaa0e8e6f6ed`；Round 5 CPU 适配器来源 `5b6b57378664f23ad394068f7e82e9c56237d80f`。
- 三套官方划分共 2,225 对。逐图身份、场景或序列、形状、RGB/标签/掩码摘要见 `frozen_manifest.csv.gz`。解压后 SHA-256 为 `69b26f551d0093df4afa90ac44600ea917b0e204f18955a21d09e611e7fbcbcc`。原始清单及运行引擎的逐文件 SHA-256 见 `freeze_hashes.json`。不把原图、真值、权重、预测或凭据入库。ETH3D 的 source_id 保留场景/文件名；内部安全 ID 必须可逆并检查唯一性。
- DIODE Depth Validation 771 张（室内 325、室外 446），全视野，官方 mask=1 与有限 0.001–350 m 交集；80 m 联合截断另报。四组预选平面留点几何检查支持标签为光轴 Z（见 preflight.md），不根据模型误差变换。KITTI 官方 selected validation 1,000 张裁好原图，16-bit PNG/256 为米，0 无效，0.001–80 m，不重裁、不用隐藏集。ETH3D 原始 distorted DSLR 454 张，13 个公开训练场景，官方小端 float32 光轴 Z，正无穷无效，0.001–100 m。
- 抽取对齐核查样本：按数据集和 DIODE 域分别对 `SHA256("3201|" + dataset + "|" + source_id)` 升序取前三，记录实际 ID、形状、方向和 RGB/真值边缘叠图的核查结论；只做输入质检，不接触模型成绩。预测恢复到真值分辨率；不能旋转、裁剪或填补真值。不得根据误差选取几何解释或修正参数。
- 本组首次评测这些完整划分，不等于所有基础模型训练时没见过。无逐图训练清单，重合未知；尤其 ETH3D 是数据集公开训练划分，不称隐藏测试。任何疑似重合单列，不凭结果剔除图像。

## 候选和评分
- 主检验 CoScale 对原始 Depth Pro 2-H+；次候选 CoScale-S、CoScale+LR 各自独立。九方法固定为原始比较器的 H+、MoGe-2-L、Student-PointMap、CoScale-S、CoScale-SV、CoScale-HF1、CoScale、Student+Fill、CoScale+LR。三模型缓存键绑定 RGB 字节 SHA 与冻结配置；精度、焦距恢复和融合阈值保持原样。仅当前 RGB 和由它生成的缓存，禁止外部内参、EXIF、标签、真值掩码、场景身份作为模型输入、其他视角、邻帧或真值尺度拟合。
- DIODE / KITTI 逐图等权；ETH3D 先逐图、再 13 场景等权，另报逐图等权。DIODE 分域另列不各投一票。三指标都使用同一有效真值像素：AbsRel、严格比例 <1.25 的 δ₁、逐图 RMSE。非正/NaN/负无穷预测取下限、正无穷取上限、有限正值截断。DIODE 80 m 对真值/预测规则沿用评分器声明。误差相对改善 (H+ − 方法)/H+；δ₁ 相对改善 (方法 − H+)/H+，另报百分点。按未舍入值判定；零分母的相对值标为不可算。
- 预测先封存内容摘要和分支日志，评分才读标签。逐集核对 9×N 唯一组合、失败及缺件，禁止静默丢图或按预测改像素掩码。配对分组 bootstrap 2,000 次、种子 3201；DIODE 按序列，KITTI 按驾驶序列，ETH3D 按场景。归因对比 H+→CoScale-S→CoScale-SV→CoScale 与 CoScale↔CoScale+LR，另报极端误差、分支、无效像素分组和辅助模型对照。
- 只有三套完整且至少两套三指标严格同步改善，才能说 CoScale 在本轮多数基准优于 H+。分别报 AbsRel 获胜、三指标同步改善、且至少一项相对改善严格 >5% / >10% 的胜数。有缺件标部分完成，历史数据分开，不把本轮结果用于调整本轮规则。
