# D 组与 F 组阶段性审计

本报告只使用已经训练完成的 D 组（32 维自由 Adaptive，d_model=96）、F 组（32 维 Adaptive + 16 维全天 inflow 统计 + 16 维小时 inflow 统计，d_model=128）和既有 64 维参考模型。A、B、C、E 仍未完成，指标保持 pending。

主结果是五个测试采样种子的 inflow MAE 均值。标准差是这五个采样种子的样本标准差（ddof=1），不是五次独立训练的标准差。选模使用验证集 inflow MAE，测试集没有参与选模。

A–E 会同时改变 Adaptive 宽度和 Backbone 宽度。F 与 64 维参考的 d_model 同为 128，是这批已完成结果里唯一同宽度的显式统计比较。

## 测试 inflow MAE

| 频率 | D 32 维 | 64 维参考 | F 统计表征 | F 相对 64 | D 相对 64 |
|---|---:|---:|---:|---:|---:|
| 30min | 2.4520 | 2.4722 | 2.6287 | 0.1565 (6.3323%) | -0.0201 (-0.8150%) |
| 1h | 2.4435 | 2.5084 | 2.7211 | 0.2127 (8.4816%) | -0.0649 (-2.5858%) |
| 2h | 2.4170 | 2.4560 | 2.5678 | 0.1118 (4.5532%) | -0.0390 (-1.5891%) |
| day | 2.4452 | 2.5447 | 2.5446 | -0.0000 (-0.0013%) | -0.0994 (-3.9072%) |

## 可以回答的问题

1. 从 0 到 128 维的完整容量曲线还没有。当前只有从头训练的 32 维和历史 64 维。上表是这两点以及 F 组的实测 inflow MAE。
2. 在已完成模型中，D 组参数量 699,136，64 维参考的记录值是 1,316,000。四个频率上 D 减 64 的 inflow MAE 为 -0.0994 到 -0.0201，D 都更低。F 组参数量 776,736。只凭这两点还不能给 8、16、128 维排参数效率。
3. 冻结 64 维模型把特征秩压到 32 的测试 inflow MAE，来自此前深度审计 `feature_rank_32`：30min 2.6180，1h 2.6391，2h 2.6143，day 2.6066。那是同一套已训练权重的压缩，不是从头训练。D 组是从头训练，两者不能当成同一次实验；直接数值见上表和 `heterogeneity_comparison.csv`。
4. 无 Adaptive 的重新训练是 A 组，目前仍在训练，不能回答它能否接近原模型。
5. 128 维是 E 组，目前仍在训练，不能判断继续加宽是否提升精度。
6. 验证集后期相对最佳点的抬升（最后 10 个 epoch 均值减最佳验证 inflow MAE）为：D 30min late-best=0.0211, D 1h late-best=0.0230, D 2h late-best=0.0073, D day late-best=0.0044, F 30min late-best=0.7315, F day late-best=0.5025, F 1h late-best=0.3575, F 2h late-best=0.4296, reference64 30min late-best=0.0169, reference64 2h late-best=0.0112, reference64 1h late-best=0.0163, reference64 day late-best=0.0186。正值表示后期平均差于最佳点。64 维没有同版逐步梯度监控，不能把 D/F 的优化曲线直接说成容量过拟合的完整证据。
7. D 与 F 的梯度裁剪比例、模块梯度 RMS 和四状态梯度余弦来自本轮监控，见对应 CSV。64 维参考运行没有这套监控，所以不能比较它的裁剪行为。
8. Adaptive 能量份额和有效秩比来自各模型自己的最佳 inflow checkpoint，见 `adaptive_energy_decomposition.csv`。比较的是各自维度下的份额和 effective rank / dimension，不是把绝对秩当成同一尺度。
9. F 相对 64 维的 inflow MAE 变化范围是 -0.0000 到 0.2127。负值表示 F 更好。两者 d_model、头数、FFN 宽度和预测头一致，差别是 64 维自由 Adaptive 对比 32 维自由 Adaptive 加 32 维 inflow 历史统计。
10. F 组两套统计 MLP 出现在更新监控里，最佳 checkpoint 的注意力输入也记录了它们的 RMS。这只说明训练中它们有尺度和更新。把输出置零或打乱的冻结干预还没有跑，因为 8 张 GPU 都在训练 A 组和 E 组。因此还不能把“有梯度”说成“预测依赖这块表征”。
11. 以 30min 的道路日均 inflow 为例，5 折 Ridge 的 R²：64 维参考的 Adaptive 时间均值是 0.967，D 组是 0.960，道路打乱对照约为 -0.02。F 组同一表征降到 0.696，而它的全天统计嵌入 R² 约为 1。后者是构造结果，不是独立发现。F 组 30min 的 ANOVA 道路主效应 A 能量份额是 0.117，低于 D 组的 0.218 和参考的 0.206；交互项 C 份额升到 0.835。有效秩与特征维的比值三者都在 0.66–0.69。其他频率见 CSV。
12. 道路规模使用训练集全天 inflow 均值的十分位，1 为最低、10 为最高，不使用测试集定义分组。最高和最低组的 MAE 在 `error_by_road_flow_decile.csv`。
最高流量组 inflow MAE：F 2h=6.6370, D 2h=6.2333, F day=6.6946, D 30min=6.4575, F 30min=6.8994, F 1h=7.4397, D day=6.3004, D 1h=6.4152, reference64 30min=6.5122, reference64 1h=6.6550, reference64 day=6.6500, reference64 2h=6.4414
最低流量组 inflow MAE：F 2h=0.2955, D 2h=0.0130, F day=0.0740, D 30min=0.0101, F 30min=0.2445, F 1h=0.1766, D day=0.0163, D 1h=0.0123, reference64 30min=0.0165, reference64 1h=0.0147, reference64 day=0.0109, reference64 2h=0.0096
13. 非典型状态按测试 inflow 相对训练集同一道路—小时均值加减一个训练集标准差划分。阈值来自训练统计，测试真值只用于事后评价。结果在 `error_by_historical_deviation.csv`。
below_history：F 2h=4.4889, D 2h=4.4448, F day=4.1530, D 30min=4.7933, F 30min=4.5072, F 1h=4.6941, D day=4.1206, D 1h=4.5375, reference64 30min=4.3411, reference64 1h=4.3984, reference64 day=4.3311, reference64 2h=4.2460
typical：F 2h=1.4868, D 2h=1.4264, F day=1.5459, D 30min=1.3881, F 30min=1.4535, F 1h=1.4846, D day=1.5560, D 1h=1.3924, reference64 30min=1.4186, reference64 1h=1.4232, reference64 day=1.6422, reference64 2h=1.4388
above_history：F 2h=6.4038, D 2h=5.8085, F day=6.1651, D 30min=6.0194, F 30min=6.8954, F 1h=7.2120, D day=5.5564, D 1h=6.0687, reference64 30min=6.2118, reference64 1h=6.3762, reference64 day=5.6628, reference64 2h=6.0734
14. 下一步不能只靠 D 和 F 决定。若目标是判断自由容量，需要等 E 组和更窄的 B/C 组。若目标是判断统计表征是否真正被使用，需要在训练结束后对 F 做置零和错位小时干预。当前同宽度证据只覆盖 F 对 64 维这一对。

## 完整性

- D 30min: epochs=100, checkpoints=True, finite=True, monitoring=True
- D 1h: epochs=100, checkpoints=True, finite=True, monitoring=True
- D 2h: epochs=100, checkpoints=True, finite=True, monitoring=True
- D day: epochs=100, checkpoints=True, finite=True, monitoring=True
- F 30min: epochs=100, checkpoints=True, finite=True, monitoring=True
- F day: epochs=100, checkpoints=True, finite=True, monitoring=True
- F 1h: epochs=100, checkpoints=True, finite=True, monitoring=True
- F 2h: epochs=100, checkpoints=True, finite=True, monitoring=True
- reference64 30min: epochs=100, checkpoints=False, finite=True, monitoring=False
- reference64 2h: epochs=100, checkpoints=False, finite=True, monitoring=False
- reference64 1h: epochs=100, checkpoints=False, finite=True, monitoring=False
- reference64 day: epochs=100, checkpoints=False, finite=True, monitoring=False

64 维参考保留了 `best_checkpoint.pt`，没有 `best_by_loss_checkpoint.pt`，也没有本轮监控目录，所以上面的 checkpoints 和 monitoring 记为 false。

F 组验证后期相对最佳点抬升 0.36–0.73，明显大于 D 组和 64 维参考的约 0.02。F 的梯度裁剪比例也更高，30min 全程约 0.934，后期约 0.670；D 的 30min 全程约 0.888，后期约 0.454。最低流量十分位上 F 的 inflow MAE 约为 0.17–0.30，D 和 64 维约为 0.01–0.02。最高流量十分位上 F 也没有低于 64 维。

冻结干预文件 `heterogeneity_intervention_results.csv` 标记为 pending，没有填入估计值。
