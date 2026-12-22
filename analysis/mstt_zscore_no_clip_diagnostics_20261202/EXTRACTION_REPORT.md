# MSTT 关闭梯度裁剪的监控审计

提取日期：2026-12-02。对象是已经跑完的实验 `state_aux_gate_d128_projected_all_train_sampling43_zscore_no_clip_monitor`。本报告只转写导出表里的数。`qc_checks.csv` 共 220 项，全部为 `pass`。没有改这四次运行的 checkpoint 或 monitoring 日志，也没有为补缺失张量再做前向。

对照是 Z-score、clip=5 的实验 `state_aux_gate_d128_projected_all_train_sampling43_monitor`。输入模式都是存储的 Z-score。差值是关闭裁剪减去 clip=5，负值表示关闭裁剪更小。

`epoch_index` 从 0 开始，等于 checkpoint 的 `best_epoch`。`epoch_no = epoch_index + 1`。

## 1. 身份与测试结果

四次运行都是 `monitor_level=4`、`clip_grad_norm=0`、`input_normalization_mode=zscore`、训练采样种子 43、模型种子 42、评估种子 42–46。100 个 epoch 都写完了，`last_checkpoint` 的 `epoch_index` 是 99。manifest 记录的 git 修订是 `4258b777a12a…`。参数量 1,316,000。`monitoring/summary.json` 的状态是 `completed`，`anomalies` 为空。`clip_scale_mean` 在每个 epoch 都是 1，`grad_norm_over_clip_fraction` 在每个 epoch 都是 0，优化器跳步次数为 0。梯度没有被缩放。

| 周期 | run_id | best `epoch_index` | 验证 inflow MAE | 测试 inflow MAE | clip=5 测试 inflow MAE | 差值 |
| --- | --- | --- | --- | --- | --- | --- |
| 30min | `20261202T163638_0ca889aa` | 66 | 2.210121491 | 2.534848999 ± 0.010290346 | 2.547499291 | -0.012650292 |
| 1h | `20261202T163639_6710ed3e` | 62 | 2.214605728 | 2.574766620 ± 0.006489623 | 2.526024393 | +0.048742227 |
| 2h | `20261202T163640_11d3d4c2` | 39 | 2.268724239 | 2.449579954 ± 0.005364768 | 2.426657942 | +0.022922012 |
| day | `20261202T163641_17f916d8` | 38 | 2.210922961 | 2.533585590 ± 0.007700272 | 2.522621309 | +0.010964280 |

测试 inflow 的标准差是五个种子的样本标准差，`ddof=1`。只有 30 分钟的测试 inflow 低于 clip=5 对照。1 小时、2 小时和全天都更高。验证集上，30 分钟、1 小时和全天的最好 inflow 低于对照，2 小时高于对照。对照的最好验证 inflow 分别是 2.234053834、2.224777414、2.256008544、2.221980578。

## 2. 梯度没有被裁，但很多 batch 仍然超过 5

`gradient_health.csv` 的全局范数是裁剪前的全参数 L2。因为阈值为 0，实际缩放系数恒为 1，实际触发比例恒为 0。`reference_over_5_fraction` 只回答“如果阈值仍是 5，有多少 batch 会超过它”。

四个周期在 `epoch_index` 0 的参考越阈比例都是 1。梯度均值约 107.8–108.6，最大值约 229.0–234.5，训练损失约 9.32–9.34。`epoch_index` 99 的梯度均值约 3.41–3.87，最大值约 10.75–14.06，参考越阈比例分别是 0.3025936599、0.1873198847、0.2622478386、0.2766570605。

参考越阈比例大于 0.99 的 epoch 数分别是 74、71、73、73。没有任何一个 epoch 的参考越阈比例为 0。关闭裁剪没有让后期的全局范数降到 5 以下。这只是范数和参考阈值的比较，不是梯度消失的判定，也不是测试误差的结论。

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
