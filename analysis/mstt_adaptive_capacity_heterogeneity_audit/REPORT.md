# 已完成 A、D、E、F 组的结果与监控审计

本报告使用已经写完 100 个 epoch、测试指标和监控的 A、D、E、F，以及 11 月 17 日的 64 维参考。B（自适应 8 维）和 C（自适应 16 维）仍在训练，测试指标保持 pending，没有补造。

主结果是五个测试采样种子的 inflow MAE 均值。标准差是这五个采样种子的样本标准差（ddof=1），不是五次独立训练的标准差。选模使用验证集 inflow MAE，测试集没有参与选模。

A、D、E 和 64 维参考同时改变 Adaptive 宽度和 d_model：A 是 0/64，D 是 32/96，参考是 64/128，E 是 128/192。F 与参考的 d_model 同为 128，比较的是 32 维自由 Adaptive 加 32 维 inflow 历史统计，对 64 维自由 Adaptive。

## 测试 inflow MAE

| 频率 | A 0 维 | D 32 维 | 64 维参考 | E 128 维 | F 统计表征 |
|---|---:|---:|---:|---:|---:|
| 30min | 2.4973 | 2.4520 | 2.4722 | 2.5713 | 2.6287 |
| 1h | 2.5621 | 2.4435 | 2.5084 | 2.5676 | 2.7211 |
| 2h | 2.4849 | 2.4170 | 2.4560 | 2.6342 | 2.5678 |
| day | 2.7144 | 2.4452 | 2.5447 | 2.7437 | 2.5446 |

四频率等权平均：

- A: 2.5647
- D: 2.4394
- reference64: 2.4953
- E: 2.6292
- F: 2.6156

## 相对 64 维参考的 inflow MAE

负值表示该组更低。

| 频率 | A | D | E | F |
|---|---:|---:|---:|---:|
| 30min | 0.0251 (1.0172%) | -0.0201 (-0.8150%) | 0.0991 (4.0087%) | 0.1565 (6.3323%) |
| 1h | 0.0537 (2.1414%) | -0.0649 (-2.5858%) | 0.0593 (2.3627%) | 0.2127 (8.4816%) |
| 2h | 0.0289 (1.1769%) | -0.0390 (-1.5891%) | 0.1782 (7.2542%) | 0.1118 (4.5532%) |
| day | 0.1698 (6.6717%) | -0.0994 (-3.9072%) | 0.1991 (7.8225%) | -0.0000 (-0.0013%) |

## 监控与训练曲线

裁剪比例来自本轮 `monitoring/steps.jsonl`。64 维参考没有这套监控目录。正的 late-best 是最后 10 个 epoch 的验证 inflow MAE 均值减去最佳 epoch。

| 组 | 频率 | 参数量 | best epoch | 后期验证抬升 | 全程裁剪比例 | 前 20 epoch | 后 20 epoch | 非有限步 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | 30min | 98656 | 64 | 0.0137 | 0.9017 | 1.0000 | 0.5196 | 0 |
| A | 1h | 98656 | 85 | 0.0086 | 0.9021 | 0.9999 | 0.5251 | 0 |
| A | 2h | 98656 | 61 | 0.0093 | 0.8940 | 1.0000 | 0.4890 | 0 |
| A | day | 98656 | 29 | 0.0602 | 0.8985 | 0.9999 | 0.5048 | 0 |
| D | 30min | 699136 | 84 | 0.0211 | 0.8883 | 1.0000 | 0.4537 | 0 |
| D | 1h | 699136 | 79 | 0.0230 | 0.8896 | 1.0000 | 0.4604 | 0 |
| D | 2h | 699136 | 66 | 0.0073 | 0.8559 | 1.0000 | 0.3179 | 0 |
| D | day | 699136 | 77 | 0.0044 | 0.8748 | 1.0000 | 0.3944 | 0 |
| E | 30min | 2598880 | 15 | 0.1953 | 0.9319 | 1.0000 | 0.6605 | 0 |
| E | 1h | 2598880 | 74 | 0.0483 | 0.9195 | 1.0000 | 0.6009 | 0 |
| E | 2h | 2598880 | 16 | 0.2030 | 0.9350 | 1.0000 | 0.6775 | 0 |
| E | day | 2598880 | 48 | 0.1126 | 0.9456 | 1.0000 | 0.7284 | 0 |
| F | 30min | 776736 | 15 | 0.7315 | 0.9337 | 1.0000 | 0.6699 | 0 |
| F | 1h | 776736 | 37 | 0.3575 | 0.9326 | 1.0000 | 0.6638 | 0 |
| F | 2h | 776736 | 16 | 0.4296 | 0.9266 | 1.0000 | 0.6331 | 0 |
| F | day | 776736 | 17 | 0.5025 | 0.9389 | 1.0000 | 0.6955 | 0 |
| reference64 | 30min | 1316000 | 76 | 0.0169 |  |  |  |  |
| reference64 | 1h | 1316000 | 75 | 0.0163 |  |  |  |  |
| reference64 | 2h | 1316000 | 75 | 0.0112 |  |  |  |  |
| reference64 | day | 1316000 | 54 | 0.0186 |  |  |  |  |

## 从这些完成组能读到的差别

容量点目前是 A、D、64 维参考和 E。B 的 8 维和 C 的 16 维还没有最终测试结果，所以 0 到 128 的曲线在这两点是空的。A–E 的 d_model 随 Adaptive 宽度一起变，这不是只改 Adaptive 宽度的对照。

A 减 64 维参考的四个频率范围是 0.0251 到 0.1698。D 是 -0.0994 到 -0.0201。E 是 0.0593 到 0.1991。F 是 -0.0000 到 0.2127。四个频率里，只有 D 在每一档都低于 64 维参考。

Adaptive 能量份额和有效秩比来自各模型自己的最佳 inflow checkpoint。A 组没有 Adaptive 表，谱记为 not_applicable。比较用的是 effective rank / dimension，不是把绝对秩当成同一尺度。

F 的统计嵌入能够解码训练日 inflow 的 mean/std。这是构造结果，不是独立发现，`statistical_probe_results.csv` 已注明。统计 MLP 出现在更新监控里，只说明训练中有尺度和更新。置零和错位小时的冻结干预没有跑，因为剩余 GPU 仍在训练 B 组和 C 组。

道路规模使用训练集全天 inflow 均值的十分位，1 为最低、10 为最高。分组不使用测试集。
最高流量组 inflow MAE：F 30min=6.8994, F 2h=6.6370, F 1h=7.4397, F day=6.6946, D 30min=6.4575, D 1h=6.4152, D 2h=6.2333, D day=6.3004, E 30min=6.7774, E 1h=6.8405, E 2h=6.9008, E day=7.3113, A 30min=6.4740, A 1h=6.6898, A 2h=6.4447, A day=7.1253, reference64 30min=6.5122, reference64 1h=6.6550, reference64 2h=6.4414, reference64 day=6.6500
最低流量组 inflow MAE：F 30min=0.2445, F 2h=0.2955, F 1h=0.1766, F day=0.0740, D 30min=0.0101, D 1h=0.0123, D 2h=0.0130, D day=0.0163, E 30min=0.1412, E 1h=0.0269, E 2h=0.2273, E day=0.1817, A 30min=0.0713, A 1h=0.0870, A 2h=0.0684, A day=0.0572, reference64 30min=0.0165, reference64 1h=0.0147, reference64 2h=0.0096, reference64 day=0.0109
非典型状态按测试 inflow 相对训练集同一道路—小时均值加减一个训练集标准差划分。阈值来自训练统计。
below_history：F 30min=4.5072, F 2h=4.4889, F 1h=4.6941, F day=4.1530, D 30min=4.7933, D 1h=4.5375, D 2h=4.4448, D day=4.1206, E 30min=4.9454, E 1h=4.1104, E 2h=4.5808, E day=3.9034, A 30min=4.5568, A 1h=4.3109, A 2h=4.4788, A day=4.7186, reference64 30min=4.3411, reference64 1h=4.3984, reference64 2h=4.2460, reference64 day=4.3311
typical：F 30min=1.4535, F 2h=1.4868, F 1h=1.4846, F day=1.5459, D 30min=1.3881, D 1h=1.3924, D 2h=1.4264, D day=1.5560, E 30min=1.5016, E 1h=1.4538, E 2h=1.6378, E day=1.7160, A 30min=1.4393, A 1h=1.4543, A 2h=1.4058, A day=1.8788, reference64 30min=1.4186, reference64 1h=1.4232, reference64 2h=1.4388, reference64 day=1.6422
above_history：F 30min=6.8954, F 2h=6.4038, F 1h=7.2120, F day=6.1651, D 30min=6.0194, D 1h=6.0687, D 2h=5.8085, D day=5.5564, E 30min=6.1486, E 1h=6.7208, E 2h=6.0887, E day=6.6971, A 30min=6.1688, A 1h=6.5938, A 2h=6.2786, A day=5.4401, reference64 30min=6.2118, reference64 1h=6.3762, reference64 2h=6.0734, reference64 day=5.6628

## 完整性

- F 30min: epochs=100, checkpoints=True, finite=True, monitoring=True
- F 2h: epochs=100, checkpoints=True, finite=True, monitoring=True
- F day: epochs=100, checkpoints=True, finite=True, monitoring=True
- F 1h: epochs=100, checkpoints=True, finite=True, monitoring=True
- D 30min: epochs=100, checkpoints=True, finite=True, monitoring=True
- D 1h: epochs=100, checkpoints=True, finite=True, monitoring=True
- D 2h: epochs=100, checkpoints=True, finite=True, monitoring=True
- D day: epochs=100, checkpoints=True, finite=True, monitoring=True
- E 2h: epochs=100, checkpoints=True, finite=True, monitoring=True
- A 30min: epochs=100, checkpoints=True, finite=True, monitoring=True
- A 1h: epochs=100, checkpoints=True, finite=True, monitoring=True
- A 2h: epochs=100, checkpoints=True, finite=True, monitoring=True
- E 1h: epochs=100, checkpoints=True, finite=True, monitoring=True
- A day: epochs=100, checkpoints=True, finite=True, monitoring=True
- E 30min: epochs=100, checkpoints=True, finite=True, monitoring=True
- E day: epochs=100, checkpoints=True, finite=True, monitoring=True
- reference64 30min: epochs=100, checkpoints=False, finite=True, monitoring=False
- reference64 1h: epochs=100, checkpoints=False, finite=True, monitoring=False
- reference64 2h: epochs=100, checkpoints=False, finite=True, monitoring=False
- reference64 day: epochs=100, checkpoints=False, finite=True, monitoring=False

64 维参考保留了 best_checkpoint.pt，没有 best_by_loss_checkpoint.pt，也没有本轮监控目录。
冻结干预文件 `heterogeneity_intervention_results.csv` 仍是 pending，没有填入估计值。
