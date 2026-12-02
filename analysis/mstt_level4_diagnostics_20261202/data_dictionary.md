# 数据字典

所有表都由 `extract_level4.py` 从数据盘只读生成。空单元格表示该记录没有这个字段，不是数值 0。`epoch_index` 从 0 起，`epoch_no` 从 1 起。checkpoint 里的 `best_epoch` 等于 `epoch_index`。

分位数若来自监控原文件，沿用其 `quantile_method`：元素数不超过 8192 时是全体，超过时是确定性 stride。输入审计的分位数定义见 `monitoring_limitations.md`。

## 文件

| 文件 | 一行是什么 |
| --- | --- |
| `run_identity.json` | 四个 run 的配置、best epoch、代码版本。来自 `resolved_config.json`、`run_metadata.json`、checkpoint 和 manifest |
| `coverage_audit.csv` | 每个预期文件的存在性、字节数、解析结果和覆盖范围 |
| `qc_checks.csv` | 身份、JSONL 重复、epoch 覆盖、预测关联与官方 MAE、输入窗口数、NaN |
| `tensor_flow_schema.csv` | 信息流的一阶段。`monitor_status=not_recorded` 表示没有数值 |
| `input_scale_audit.csv` | 一个周期、一个 split、一个种子、一个时间范围、一个通道、一种表示 |
| `gradient_health.csv` | 一个 epoch 的全局健康记录。梯度范数是裁剪前的全参数范数 |
| `parameter_dynamics.csv` | 一个 epoch 的第一个训练 step 上的一个参数采样 |
| `module_dynamics.csv` | 监控原有的模块汇总，以及由参数行算出的中位数。`source` 列区分二者 |
| `channel_variance_summary.csv` | 一个 epoch、一个通道方差向量的汇总 |
| `channel_variance_values.csv` | 上面那个向量的每个下标。体积较大，但是数值本身，不是再抽样 |
| `activation_and_gate_diagnostics.csv` | hook 汇总、门控 probe、八维分组、SwiGLU 导数。不同 `record_type` 不能混成一个分布 |
| `attention_diagnostics.csv` | 一个 probe、一个 head、一种注意力。`history_mass_mean` 只属于时间注意力，12 个数用竖线连接 |
| `task_gradient_cosines.csv` | 一个阶段、一对状态。只对应一个参数和一个训练 probe |
| `conservation_projection_diagnostics.csv` | 两种 scope：`mechanism_probe` 是单窗口；其余行是官方指标文件里的标量或展平后的权重统计 |
| `full_prediction_associations.csv` | 官方预测的误差桶。没有门控 |
| `probe_replay_associations.csv` | 固定 4 个窗口回放的误差桶。`gate_mean_of_per_road_32d_mean` 只属于这些窗口 |
| `evidence_index.csv` | 报告引用的官方测试指标，以及每个产物文件的指针 |
| `headline_numbers.json` | 写报告时用的紧凑数值。门控部分是每个 probe 的原始记录，不是再平均后的新定义 |
| `checksums.csv` | 本目录产物的 sha256。在全部文件写完后生成，不包含它自己 |

## 输入表

- `representation=input_scaler` / `target_scaler`：scaler 定义，没有样本分布。
- `representation=raw`：物理单位。`std_population` 是 ddof 0。`zero_fraction` 是值等于 0 的比例。
- `representation=standardized`：`(raw - input_scaler_mean) / input_scaler_std`。`abs_gt_*_fraction` 是这个 z-score 的绝对值超过阈值的精确比例。
- `scope=all_history_steps`：`[window, 12, 1406]`。`scope=last_observed_step` 只取模型要预测的那个最后一步。门控监控用的是后一种时间范围里的最后一步。
- `split=train` 且 `sampling_seed=43` 才是这轮优化器见过的训练窗。`split=scaler_fit_train` 且 seed 42 是拟合 scaler 的训练窗，不是这轮的训练分布。
- `count_eq_0_*` 与 `*_given_count_gt_0` 只出现在速度或计数通道。`count=0` 的速度是生成数据时留下的 0，不是测到的静止车速。计数不是唯一车辆数。

## 参数表

- `grad_rms_preclip_sampled`、`grad_l2_preclip_sampled`：采样元素上的 RMS 和 L2，裁剪前。
- `update_rms_after_optimizer`、`relative_update_sampled`：AdamW 更新后的参数变化。分母是采样权重的 L2 加 `1e-12`。`zero_denominator` 表示采样权重 L2 为 0。
- `index_kind=rows` 时，`embedding_observation` 说明零梯度可能只是该行没出现在这个 step。
- 全局是否越过 clip 5，只看 `gradient_health.csv` 的 `grad_norm_over_clip_fraction`。它是该 epoch 所有 batch 里，裁剪前全局范数大于 5 的比例。

## 激活与门控

- `record_type=probe_eval_hook`：八个 probe 的张量摘要的等权平均。dropout 关闭。
- `record_type=mechanism_probe` 且没有 `state_group`：最后一个历史步上全部道路、全部 32 个门控系数。
- 有 `state_group`：其中连续的 8 维，对应一个交通状态分支。
- `fraction_below_0.05` 与 `fraction_above_1.95` 的阈值是监控常量 `GATE_LOW` / `GATE_HIGH`。
- `gate_sigmoid_derivative_mean_all_steps` 是 `σ(z)(1-σ(z))`。门控值是 `2σ(z)`，它对 logit 的导数是这个量的 2 倍。文件里没有把二者相乘。
- `count0_all_state_mae`：该 probe 上 `count=0` 的道路，四个状态绝对误差一起取的均值，不是 inflow MAE。
- `record_type=swiglu_derivative`：`fraction_silu_derivative_lt_0.01` 比较的是导数本身小于 0.01，不是绝对值。SiLU 导数中位数是该 probe 窗口内全部位置的中位数。

## 注意力

- `normalized_entropy_mean = entropy_mean / log(key_count)`。时间注意力 `key_count=12`，均匀分布的熵是 `log(12)`。空间注意力 `key_count=1406`，均匀分布的熵是 `log(1406)`。
- `top1_mass_mean` 是每个查询的最大权重，再对查询平均。`topk` 为 3。
- `self_weight_mean`：时间注意力是 12×12 的对角线；空间注意力是查询道路对它自己的权重。
- 这些数在 eval 模式、没有注意力 dropout 的条件下重算 softmax，不是训练 step 里被 dropout 之后的权重。

## 守恒

- `scope=mechanism_probe` 的 `error_change_mae = mean(|final-y| - |raw-y|)`。负数表示这个 probe 上投影后绝对误差变小。
- 官方 `conservation_mae` 是最终物理预测的 `|N_end - N_start - inflow + outflow|` 的均值。`raw_conservation_mae` 是投影前。
- 官方 `projection_correction_mae` 是 `|final_physical - raw_physical|` 在四个状态和全部道路槽上的均值，不是某一状态的 MAE 改善。
- `correction_weights.<state>.std` 是指标文件里的 NumPy `std`（ddof 0）。五个种子的 `std` 行才是种子间样本标准差，ddof 1。
- `aggregation=mean` 是五个种子指标的等权平均，不是按道路槽加权后再平均。

## 关联表

- 全量表的 `aggregation=per_seed_road_slots` 时，MAE 的权重是该种子内部的道路槽。
- 全量表的 `aggregation=unweighted_mean_of_per_seed_metrics` 时，MAE 是五个种子 MAE 的等权平均。`road_slot_count_sum` 只是五次计数之和，不能拿来重算这个 MAE。
- `by_count` 的键是 `0`、`1`、`2-4`、`5+`。`by_speed` 在 `count=0` 时的键是 `count_0_excluded`，其余是 `0-20`、`20-40`、`40-60`、`60+`（km/h，左闭右开，60 含在 `60+`）。`by_hour` 是 `target_slot // 12`。
- probe 表的采样种子固定是 42，每个 split 四个窗口。它的门控列不能按道路或日期贴回全量表。

## 质量标记

`qc_checks.csv` 里 `pass` 表示该项检查与源文件一致。`fail` 表示导出或源数据没有满足该检查，报告里会写出具体差值，不会把失败改记成通过。
