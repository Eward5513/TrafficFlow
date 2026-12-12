# CPU2 时间表征 E 注意力审计停点

**INCOMPLETE · 已按用户要求停止**

2026-12-12 21:20:05（上海时间，13:20:05 UTC）。已停止本轮 tmux 会话和进程组，协调器锁已释放。无自动重启。

分支 `dev/cpu2`，实施前父提交 `ee309d787e4869d7f9617cf7c6e74fa36d7469ce`，实际运行的源码提交 `58bf711eb6e9413ca555783b942a1430db174693`。冻结的是四个 `tod_jointhour` checkpoint，model seed 42。未训练或写回模型。以下均为三时段分层审计窗口，不能当作官方全窗口分数。

## 进度

前八个阶段共 616 个任务的完成收据已归档。最后完整完成的是 `discovery`。紧接着的 `depth` 在第一批工作进程计算途中停止。

| 阶段 | 完成分片 | 可用证据 |
|---|---:|---|
| identity_qc | 8/8 | 24 个真实锚点窗，生产前向、显式 AV、后半段重放、移除 hook 和数学边界检查 |
| train_validation_capture | 152/152 | 另 456 窗，加上锚点共 240 个训练窗和 240 个验证窗 |
| bases | 16/16 | 按频率和头分别拟合的均值、左右子空间、样本模式及分组 |
| spectral_anchors | 16/16 | 96 个 t11 矩阵的四个视图，共 384 个精确谱 |
| validation_geometry | 320/320 | 五个采样 seed 的 240 个验证窗，共 3,840 个头与视图组合 |
| train_shared | 80/80 | 训练窗 t11 共享对照，9,600 条候选窗记录 |
| robust | 8/8 | 96 次 PCP 和训练锚点 NMF 初值对照，300 条候选窗记录 |
| discovery | 16/16 | 验证 seed 42 的 48 窗，66 个主预算和对照共 7,248 条记录 |
| depth | **0/16** | 8 个分片计算中、8 个待处理时停止，无完成收据，未计入结果 |

实际完成 528 次完整前向、16,908 次后半段重放、67,440 次矩阵应用。完整前向包括 480 次原生捕获和 48 次额外 QC 前向。干预记录含原生基准，次数与重放次数不同。运行使用 128 个可见逻辑核，恒等检查 1×1，提取 12×8，重分解与干预 8×15。首个任务开始至停止约 34 分 49 秒，包含阶段切换。详见 [阶段收据汇总](stopped/stage_coverage.csv)。

**未完成** 全历史联合验证。待验证的主候选按 30min、1h、2h、day 分别为 22、26、24、25 个，见 [首轮计划](stopped/depth_planned_only.json)。尚未进行预算扩展、五 seed 全历史复核、冻结、测试集捕获和评估、机制干预、独立成本测量及最终报告。test.json 只是元数据清单。PLAN.json 中的全程数量是计划，实绩见 [停止时汇总](stopped/SUMMARY.json)。

## 截至停止时能看出的结果

以下只比较 **validation，sampling seed 42，t=11 四头，12 窗/频率**。MAE 是守恒投影后的原始单位 inflow MAE。两个秩 16 方法都包含均匀背景。完整预算见 [分层窗口汇总](stopped/window_summary.csv)。

| 频率 | 原生 MAE | 逐样本 centered SVD 的 AV 相对误差 | 共享 UV 的 AV 相对误差 | 逐样本 MAE | 共享 UV MAE |
|---|---:|---:|---:|---:|---:|
| 30min | 3.003703 | 0.984% | 20.713% | 3.003573 | 2.974126 |
| 1h | 3.048806 | 1.370% | 22.730% | 3.048829 | 3.000402 |
| 2h | 3.081965 | 1.712% | 25.905% | 3.082339 | 3.075614 |
| day | 3.007669 | 1.599% | 23.244% | 3.007810 | 2.984453 |

在这组末步窗口上，逐样本方向更能保持 AV，任务 MAE 的排序却不同。flatten 头还读取另外 11 个历史位置，不能据此认定整层可压缩、共享方案胜出或四频率共同通过。

- [数值检查](stopped/numerical_qc.csv)中，原生 context 的后半段重放与原生最终预测逐值一致。显式 AV 最大绝对差约 3.10×10⁻⁶。显式 raw 守恒残差的最大相对 Frobenius 误差约 1.018×10⁻⁵，略超建议值，按训练尺度传播后的逐元素检查通过。
- 96 次 PCP 均达到原始约束残差阈值。L 的秩中位数 402，S 支持密度中位数 30.05%。组合表示估计中位数 9,282,784 字节，超过稠密 FP32 的 7,907,344 字节。重建近恒等无法证明节省。
- 1,680 次 NMF 含训练随机初始化，1,309 次被标为未收敛。保留这些记录，仅作迭代诊断。分头结果见 [matrix_by_head.csv](stopped/matrix_by_head.csv)。

## 归档和恢复

`stopped/` 包含每个已完成阶段的压缩 JSONL，每行有 task_id 和 row。文件名与阶段一致，保留逐窗指标、分层、投影前后误差与物理检查。receipts.jsonl.gz 保留所有已完成分片的输出路径和 SHA256。打包时核对了完成收据、rows.json 与逐矩阵 JSONL 的摘要及行数。矩阵、模型中间张量和未完成的 .partial 仅留本机。再次恢复时会核验大文件摘要。归档索引见 [SNAPSHOT_MANIFEST.json](SNAPSHOT_MANIFEST.json)。

本机目录为 `/data/tzhang174/trafficflow-local/tmp/trafficflow/audits/cpu2-e-attention-matrix-factorization-20261212/`。进度文件为 status.json、progress.jsonl，日志为 run.log，已完成任务索引为 receipts.json。若日后决定继续，在保留四根路径、当前源码与本机缓存的 CPU2 工作树中使用以下命令。第一条只读状态，第二条会实际恢复计算。本次停止后未执行恢复。

```bash
python -m analysis.mstt_attention_matrix_factorization_audit --status
python -m analysis.mstt_attention_matrix_factorization_audit --resume --audit-id cpu2-e-attention-matrix-factorization-20261212
```

恢复时会核验前八阶段并从没有完成收据的 depth 分片重新开始。不要用 --run 覆盖现有 ID。尚未完成的后续阶段没有经过全程运行验证。
