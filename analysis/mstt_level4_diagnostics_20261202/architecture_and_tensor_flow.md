# MSTT 信息流（本轮四级监控实际跑到的结构）

描述对象是实验 `state_aux_gate_d128_projected_all_train_sampling43_monitor` 写出监控时的代码，git `5082b980119bdf7d44a38888d2620a39fcb073f9`（manifest 里的 `git_revision`）。`MSTT/monitoring.py` 相对该提交没有差异。当时的 `InputEmbedding.forward` 在拼完 64 维基础嵌入后做一次 dropout，再由 `MSTT._embed_shared` 拼接自适应嵌入；该提交没有 `embedding_dropout_scope` 字段。当前工作区后来加上的这个字段，默认值 `base` 与上述位置一致，但本轮 `resolved_config.json` 里该键是缺失的，不能把它写成当时已经配置过的开关。

形状里的 1406 来自这四次运行的 `num_nodes`。`B` 是 batch，训练 batch size 是 16。监控 probe 的 batch 是 1。

## 路径

```text
x_raw [B, 12, 1406, 6]          物理单位
  四个状态：车辆数
  average_speed_raw：km/h
  speed_observation_count：该路在 5 分钟内贡献的有效逐秒 FCD 快照条数
        |  输入 z-score（见下，与目标 scaler 不是同一套）
x     [B, 12, 1406, 6]
        |
        +-- 前四个通道，各自 Linear(1,8) -> SiLU -> Linear(8,8)
        |       四条分支互不共享参数，得到四段 8 维，拼成 [B,12,1406,32]
        |
        +-- 后两个通道进入 AuxiliaryStateGate
                Linear(2,32) -> SiLU -> Linear(32,32) -> g = 2 * sigmoid(logits)
                最后一层权重和偏置零初始化，有限输入上的初始 g = 1
                g 的形状是 [B,12,1406,32]，数值在 (0, 2)
        |
        门控后的 value = 32 维状态嵌入 * g          逐元素，发生在拼接道路/TOD/DOW 之前
        |
        拼接 node 16 + TOD 8 + DOW 8
        = base [B, 12, 1406, 64]
        |
        Dropout(p=0.1)          只作用在这 64 维上；训练时生效，eval probe 和最终测试前向里关闭
        |
        拼接 adaptive table [12, 1406, 64]（与输入数值、日历无关）
        = hidden [B, 12, 1406, 128]
        这一步没有第二次 dropout。128 维整体没有再乘 0.1 的嵌入 dropout。
        |
        时间子层：
          RMSNorm(128) -> 双向时间注意力（4 head，head_dim 32，QK-RMSNorm，RoPE，softmax 在 12 个历史步上）
          -> 注意力 Dropout(p=0.1，只在训练) -> 输出投影
          -> 残差 Dropout(p=0.1) 加回子层输入
        空间子层：
          RMSNorm -> 全局空间注意力（4 head，head_dim 32，QK-RMSNorm，无 RoPE，softmax 在全部 1406 条路）
          -> 注意力 Dropout -> 输出投影
          -> 残差 Dropout 加回
        FFN：
          RMSNorm -> SwiGLU: W_out( SiLU(W_gate x) * (W_value x) )
          W_gate、W_value、W_out 都没有 bias；隐层 176
          -> 残差 Dropout 加回
        |
        Head RMSNorm
        展平 12 * 128 = 1536
        Linear(1536, 4) = raw_pred，标准化目标单位
        |
        ConservationProjection（fp32）：
          取最后一个历史步的 128 维 hidden，与 raw_pred 拼接成 132
          Linear(132,32) -> SiLU -> Linear(32,4) -> softmax，得到四个校正权重
          最后一层零初始化
          raw_physical = raw_pred * target_std + target_mean
          final_physical = raw_physical - residual * (a * weights)
          residual = N_end - N_start - inflow + outflow
          a = (-1, +1, -1, +1)
          final_pred = (final_physical - target_mean) / target_std
```

`forward` 返回的是标准化的 `final_pred`。官方预测文件里的 `pred_raw` 是投影之后的物理量。`raw_pred_physical` 才是投影前的头输出物理量。`forward_with_aux` 里的 `raw_pred` / `final_pred` 仍是标准化值。

## 两套标准化

模型输入的六个通道用输入 scaler：

- 四个状态来自该数据集 `state_normalization.json` 的 `input.p5_p15`。这是低渗透观测的尺度，不是全量车流的尺度。
- `average_speed_raw` 和 `speed_observation_count` 来自该数据集的 `all_sp_c_normalization.json`。
- 两套输入统计都是在 sampling seed 42 的训练日上拟合的。本轮训练窗口是 seed 43。

预测和守恒投影用 `state_normalization.json` 的 `target`。四个目标均值大约是 11 和 1.4 量级的全量车辆数，与 `p5_p15` 输入均值不是同一组数。损失在反标准化后的车辆数上计算：`final_mae_raw + 0.5 * raw_mae_raw + 0 * raw_conservation_mae`。checkpoint 按五个验证种子的 inflow MAE 等权平均选取，测试不参与选取。

## Dropout 的三个位置

| 位置 | 概率 | 作用张量 | 何时生效 |
| --- | --- | --- | --- |
| 嵌入 dropout | 0.1 | 拼好的 64 维 base（门控后的 value、node、TOD、DOW） | 训练；在拼接 64 维 adaptive 之前 |
| 注意力 dropout | 0.1 | 时间/空间 softmax 权重 | 仅 `model.training` 为真 |
| 残差 dropout | 0.1 | 时间分支、空间分支、FFN 分支各自的输出 | 训练；加回主分支之前 |

自适应嵌入不在这 64 维 dropout 里面。不能把这三处写成“整个 128 维输入统一经过 0.1 dropout”。

## 优化

AdamW，初始学习率 0.001，weight decay 0.0001，clip 5。调度是 `libcity_cosine_warmup`：5 个 epoch 从 `1e-6` 升到 0.001，余弦降到 `lr_min=1e-6`，共 100 个 epoch，无早停。`amp` 是 `none`。梯度监控里的全局范数是 `clip_grad_norm_` 返回的裁剪前总范数。参数表里的梯度是同一步、裁剪前、按该参数采样规则取出的元素；更新是 AdamW step 之后的参数变化。

## 监控采样，不是每一层都有激活

Level 1 每个 epoch 一条 health。Level 2 在 epoch 1 和每 5 个 epoch 的第一个训练 step 上采样参数，并用固定 probe 做 eval 前向。Level 3 在初始化、epoch 1/5/20/50/100 和恢复后的 best checkpoint 上记录机制。Level 4 在 best checkpoint 和官方预测齐全之后写关联表。

`epoch_index` 从 0 开始，与 checkpoint 的 `best_epoch`、训练循环变量 `epoch` 相同。`epoch_no = epoch_index + 1`。

固定 probe 是 4 个训练窗口（seed 43）和 4 个验证窗口（seed 42）。空间/时间注意力只分析 manifest 里的 16 条查询路。机制记录在 eval 模式，dropout 关闭。

对应到每一阶段有没有监控，见 `tensor_flow_schema.csv` 的 `monitor_status`。标成 `not_recorded` 的阶段没有数值，不能用相邻层代替。
