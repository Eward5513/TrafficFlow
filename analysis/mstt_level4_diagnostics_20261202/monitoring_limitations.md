# 现有四级监控回答不了的问题

结论只针对 `state_aux_gate_d128_projected_all_train_sampling43_monitor` 这四次已完成运行。监控实现以写出这些文件的 `MSTT/monitoring.py` 为准。下面每一项都写了：有没有直接记录、缺的是什么、如果要补应该从哪一层取。本次没有启动 checkpoint 回放，也没有为补这些空洞跑 GPU。

| 问题 | 直接数据 | 缺什么 | 应从哪里取 |
| --- | --- | --- | --- |
| 标准化输入是否有极端值 | 有，但是这次离线扫描窗口得到的，不是监控日志里的张量 | 监控本身不保存输入分布 | `all_sp_c.npz` 的 `x` / `x_raw` 与两套 scaler。结果在 `input_scale_audit.csv` |
| 64 维 base 与 64 维 adaptive 的 RMS 比 | `not_recorded` | 拼接前后的两个 64 维张量都没有 | `InputEmbedding` 输出与 `adaptive.adaptive_embedding`，在 `MSTT._embed_shared` 拼接前 |
| TSF 各残差分支相对主分支的尺度 | `not_recorded` | hook 只看到子层输出，残差相加之后的 hidden 没有统计 | `MSTTBlock.forward` 里三次 `hidden + dropout(branch)` 的两侧 |
| RMSNorm 前后的分布 | `not_recorded` | 只保存了 norm 的可训练 scale。这些权重被记在模块名 `blocks` 下，因为前缀匹配不到 `temporal_norm` / `spatial_norm` / `ffn_norm` | `blocks.0.temporal_norm`、`spatial_norm`、`ffn_norm` 和 `head.norm` 的输入与输出 |
| Q、K、V 的数值尺度 | `not_recorded` | 注意力日志只有 softmax 之后的熵和 top-k 质量 | `TemporalSelfAttention` / `GlobalSpatialAttention` 的 `qkv` 输出，以及 QK-RMSNorm、RoPE 之后 |
| Softmax 前的注意力 logits | `not_recorded` | 同上 | `scores = q k^T / sqrt(head_dim)`，head_dim 是 32 |
| Value MLP 的 SiLU 前激活和导数 | `not_recorded` | hook 打在整条 `Sequential` 上，记录的是第二层 Linear 之后的 8 维，不是 SiLU 的输入或导数 | `embedding.value_mlps.{0-3}.0` 的输出，以及 SiLU 导数 |
| 速度门控的 sigmoid logit | `not_recorded` | 存了 `g=2*sigmoid(z)` 和 `σ(z)(1-σ(z))` 的均值，没有存 `z` | `embedding.auxiliary_gate.last` 的输出 |
| 门控前后 32 维状态嵌入的 RMS 比 | `not_recorded` | 乘法 `embedded * g` 没有 hook | `embedding.py` 里乘法前后的两个 `[...,32]` |
| Flatten Head 各历史步对输出的贡献 | `not_recorded` | `Linear(1536,4)` 把 12 步和 128 维一起乘完，没有按时间切分权重或激活 | `head.proj.weight` 按每 128 列切成 12 段，再与 head RMSNorm 之后的各步隐藏状态相乘 |
| 误差梯度与门控、投影的逐样本关系 | `not_recorded` | 全量关联表没有门控。Probe 上的门控和误差是窗口级或道路桶级均值，不是逐道路的配对样本 | 需要在 best checkpoint 上对固定样本保存每个道路的 `g`、投影权重、四状态误差；现有 `probe_replay` 只保留了聚合 |

## 已经有、但容易被说大的记录

这些不是缺失，但统计范围比“整个网络、所有样本”窄。

- 参数梯度只来自每个指定 epoch 的第一个训练 step，而且发生在 `clip_grad_norm_` 之前。更新发生在 AdamW step 之后。`relative_update` 不是 `lr * grad / weight`。
- `adaptive.adaptive_embedding` 和 `node_embedding.weight` 只观察 manifest 里的 16 条路。某一行梯度为零，可能只是这个 step 没有用到该行，监控原文已经写了这句。
- 元素数超过 65536 的参数会抽 4096 个下标。这一轮自适应表走的是道路行采样，不是这一种扁平抽样；导出的 `index_kind` 以日志为准。
- `probe_eval` 的 p05/p50/p95 是八个 probe 各自的分位数再取平均，不是把 probe 拼起来之后的分位数。
- 门控分位数在元素数超过 8192 时用确定性 stride。均值、RMS、小于 0.05 和大于 1.95 的比例是在全部有限元素上算的。门控摘要用的是最后一个历史步；`gate_sigmoid_derivative_mean` 用的是全部 12 步。
- 时间注意力的 key 只有 12 个历史步，查询是 16 条路的全部时间步。空间注意力的 key 是全部 1406 条路，查询只是 16 条路在时刻 0、3、7、11。没有保存 N×N 或 T×T 矩阵。
- 四状态梯度余弦只有 `blocks.0.ffn.w_out.weight` 和第一个训练 probe。初始化阶段没有这条梯度。
- 全量 `by_date` / `by_hour` / `by_road` / `by_count` / `by_speed` 没有门控，也没有逐状态投影校正。官方指标里的 `projection_correction_mae` 是四个状态和全部道路槽的平均绝对修正，不是逐状态。逐状态校正权重的 mean/std/分位数在每个评估种子的 `correction_weights` 里，那是全量评估，不是 probe。
- Probe 回放的 `gate_mean` 是“每条路 32 维门控的均值，再在桶内平均”。不能把它填进全量表。

## 输入扫描本身的限制

`input_scale_audit.csv` 是这次用 CPU 对窗口 `x_raw` 做的只读统计，不是训练时写下的监控。

- 连续通道的 p05/p50/p95 在样本数超过 1,048,576 时来自 Algorithm R 水库，再对水库做 NumPy `linear` 分位数。均值、标准差、最小、最大、零值比例、标准化后绝对值超过 3/5/10 的比例是全量精确计数。
- `speed_observation_count` 的分位数来自精确整数直方图，对应 NumPy linear / Hyndman-Fan type 7：位置 `p * (n - 1)`。
- 标准化分位数是原始分位数的仿射变换 `(q - mean) / std`，与上面的分位数定义一致。
- 标准差是总体标准差 `sqrt(mean((x-mean)^2))`，也就是 ddof 0。scaler 文件自己的 `ddof` 另记在 scaler 行，不保证与这个描述统计的 ddof 相同。
- `scaler_fit_train` 是 seed 42 的训练日，用来对照拟合 scaler 的样本。模型实际训练吃的是 `split=train, sampling_seed=43`。

## 本次没有做的补采集

补上表中的 `not_recorded` 项需要读取 best checkpoint，在固定 probe 上注册 forward hook。四次运行各约 16 MB 权重，单窗口前向可以在 CPU 上完成，但不是这次交付的一部分。没有改训练代码，也没有占用 GPU。若以后补采，建议只跑 manifest 里已经固定的 8 个 probe 加上 test 的 4 个 probe，每个周期一次，保存上述缺失张量的 mean/RMS/分位数，仍然不要保存完整注意力矩阵或全量预测。

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
