# MSTT


> 新正式任务沿用完整实验目录，训练写入 `training/seed_<model_seed>/<run_id>/`，单实验审计写入 `audit/<审计名>/<批次ID>/<代次ID>/`。下文旧布局及统计为历史记录，恢复按锁定的原路径。原件分别验收到 CPU2，每次结束更新本工作树索引。常规交付只含 Markdown 报告与索引，另行授权的审计原件例外见[归档与恢复说明](../analysis/EXPERIMENT_DELIVERY.md)。不自动推送。

MSTT is the project backbone: one temporal attention, one spatial attention,
and one SwiGLU. Finished experiments that are no longer trained from this
tree are recorded in [TRAINING_RESULTS.md](TRAINING_RESULTS.md).

`configs/default.json` is the program default used by the CLI when no other
config is passed. The current research parent and control is Temporal Mix E,
`configs/time_decomposition/tod_jointhour.json`. See [AGENTS.md](AGENTS.md).
Other layouts and schedulers are in
[IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md), which is not the
research baseline.

## Layout

```text
MSTT/
├── train.py
├── evaluate.py
├── run_experiments.py
├── run_all_sp_c_state_aux_gate.sh
├── config.py
├── trainer.py
├── configs/default.json
├── configs/experiment_A_separate_value_mlp_projected.json
├── configs/all_sp_c_state_aux_gate_d128_projected_all.json
├── model/
│   ├── embedding.py
│   ├── adaptive_embedding.py
│   ├── attention.py
│   ├── transformer_block.py
│   ├── ffn.py
│   ├── head.py
│   ├── conservation.py
│   ├── auxiliary_gate.py
│   └── mstt.py
├── data/
└── utils/
```

`model/` does not open datasets or branch on task names. The graph is passed
in. A new spatial attention registers in `SPATIAL_ATTENTION`. A new traffic
input is added beside `InputEmbedding`, not inside `mstt.py`.

## Three paths

| Path | Config | Task |
| --- | --- | --- |
| Default single TSF | `configs/default.json` | `I2I` or `All2All` |
| Four value MLPs, shared TSF, projection | `configs/experiment_A_separate_value_mlp_projected.json` | `All2All` |
| Speed and count gate on those four MLPs | `configs/all_sp_c_state_aux_gate_d128_projected_all.json` | `AllSpC2All` |

The default copies the frozen run `single_tsf_adaptive128_100ep`, including
`ffn_hidden_dim=176`. Value is 32, road 16, TOD 8, DOW 8, then a 64-d
adaptive embedding. One T→S→FFN block uses global spatial attention, QK-Norm,
and temporal RoPE. The head is flatten.

The four-state control keeps that block and head. Each state has its own
`Linear(1, 8) → SiLU → Linear(8, 8)`. Conservation projection uses raw-loss
weight 0.5.

The gate uses the same four MLPs and the same block. Standardized
`average_speed_raw` and `speed_observation_count` only build

```text
g = 2 * sigmoid(Linear(32, 32)(SiLU(Linear(2, 32)(aux))))
```

`g` starts at 1 and multiplies the 32-d state embedding before the road,
TOD, and DOW tables. `configs/all_sp_c_state_aux_gate_independent_mlp_d128_projected_all.json`
keeps that multiplication and replaces only the auxiliary map: separate
`Linear(1, 8) → SiLU → Linear(8, 8)` MLPs for speed and count, concatenated
to 16, then one zero-initialized `Linear(16, 32)`. The same JSON is reused
for another frequency or penetration by passing that dataset id and its
observation key.
`bash MSTT/run_all_sp_c_state_aux_gate.sh GPU [GPU ...]` launches the four
`p10_p20` datasets.

## Data and selection

Train on sampling seed 42. Validation and test score seeds 42, 43, 44, 45,
and 46. The checkpoint is the lowest mean raw validation MAE. All2All and
AllSpC2All select on the mean validation inflow MAE. Test does not select
the checkpoint. Channel order is inflow, outflow, accumulation_start,
accumulation_end.

Windows live under
`training_data_3s/datasets/<dataset_id>/sampling_seeds/seed_<id>/flow/`.
The graph is `training_data_3s/graph/r_graph.npz`. Results go to
`training_results_3s/datasets/<dataset_id>/physical_<version>/MSTT/in_<input>__out_<target>/<observation_key>/<experiment_id>/training/seed_<model_seed>/<run_id>/`.
A new run gets its own `run_id`.

```bash
python MSTT/train.py --task I2I --penetration p05
python MSTT/train.py --config MSTT/configs/experiment_A_separate_value_mlp_projected.json \
  --task All2All --dataset-id variable_30min_p5_p15 --penetration p5_p15 --gpu 0
python MSTT/train.py --config MSTT/configs/all_sp_c_state_aux_gate_d128_projected_all.json \
  --task AllSpC2All --dataset-id variable_30min_p5_p15 --penetration p5_p15 --gpu 0
python MSTT/train.py --config MSTT/configs/all_sp_c_state_aux_gate_d128_projected_mixed_norm_e.json \
  --task AllSpC2All --dataset-id variable_30min_p5_p15 --penetration p5_p15 \
  --train-sampling-seed 43 --monitor-enabled true --gpu 0
python MSTT/evaluate.py --run-dir <run directory> --splits validation test
```

`--max-train-batches` and `--max-eval-batches` write a smoke run under a
`_smoke` segment. Do not point that at an official experiment directory.

The four-state All2All config sets `experiment_id` to
`separate_value_mlp_projected`. `--experiment-id` still overrides that name.
Finished and retired runs, including the four-TSF family and the shared-TSF
MLP head, are recorded in [TRAINING_RESULTS.md](TRAINING_RESULTS.md).
The adaptive widths 0, 8, and 16 on 5%–15% are in that file; their result
directories were removed from the data disk after the five-seed metrics were copied.

## RoadDowTod32

`adaptive_embedding_index_mode = road_dow_tod` (config `MSTT/configs/road_dow_tod/road_dow_tod32.json`) swaps the Adaptive32 road x relative-position table for a free road x week-slot table `[2016,N,32]`. `python MSTT/run_road_dow_tod32.py` trains the four frequencies, runs the audits in `analysis/mstt_road_dow_tod32/` and writes the Chinese report; see [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md) for the semantics.

## RoadTOD32 and independent NID32

`adaptive_embedding_index_mode = road_tod` (config `MSTT/configs/road_tod32/road_tod32.json`) is a free road x time-of-day table `[288,N,32]` shared across weekdays; `fixed_zero_tail_dim` (config `MSTT/configs/nid32_zero32/nid32_zero32.json`) gives Value32 | NID32 | zero 32 with no other identity. `python MSTT/run_road_tod32_nid32.py` launches the eight trainings (A and B x four frequencies) under a 50-CPU budget, dispatches the audits in `analysis/mstt_road_tod32_nid32/` after training and writes the Chinese report to `analysis/mstt_road_tod32_nid32/report/`; see [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md).

## GPU4 自动学习样本分配

[实验说明与操作命令](../analysis/mstt_auto_functional_routing/README.md) 和
[GPU4 机器盘点](../analysis/mstt_auto_functional_routing/MACHINE_CONTEXT_GPU4.md)
对应独立入口 `MSTT.run_auto_functional_routing`。仅五个 AFR 配置启用
`direct_final` 和验证 RAM 缓存，默认训练路径继续暂存并发布。

[AFR v4 独立完整表征分类](../analysis/mstt_auto_functional_routing/oracle_learnability/full_representation/README.md)
使用独立入口和 `model/input_router.py`，从原始 12 步观测联合训练输入表征与分类头。
原专家和 v3 监督只读。正式执行、恢复、审计与单独提交结果的命令见该说明。

[AFR v5 完整时序路由与两阶段独立 TSF](../analysis/mstt_auto_functional_routing/oracle_learnability/temporal/README.md)
使用独立的 `model/temporal_router/`。冻结原 C/E 预测，比较时间平均、展开和可训练前缀副本。
启动、恢复与审计命令见该说明。

## AFR 双专家离线特征回归

[GPU4 第二阶段计划与命令](../analysis/mstt_auto_functional_routing/stage2/README.md) 使用专用任务
`AFRStack2I`，由独立控制器解析 `configs/afr_stack.json`。复用普通 MSTT 单变量回归与正式暂存发布，保留旧任务枚举和 AFR 直写限制。

## GPU4 独立观测与未观测流入

[八项训练、恢复与配对审计](../analysis/mstt_observation_model/README.md) 使用
`MSTT.run_observation_model` 和 `configs/observation_model/matrix.json`。
History2X、History2U 仅由该控制器调用。两者沿用 TimeE 的六通道输入和时间表，
复用 A 的末槽 Value 屏蔽，单标量 flatten 头不投影。各自的 inflow 指标对应
`target_type` 指定的人群。原观测矫正 A/B/C 的入口和矩阵保持独立。

## TimeE 的四态 MSE 与观测下界

单次 30min 实验 `timee_mse_joint_obs_lower_v1` 使用独立配置
`configs/observation_model/timee_mse_joint_obs_lower_v1.json`。
训练和评估共用四态联合投影，投影后原尺度 MSE 加 0.5 倍头部原尺度 MSE。
动用 GPU4 前须通过[该批次的准入与恢复入口](../analysis/mstt_observation_model/README.md#timee-四态联合投影单次实验)。
TimeE 母配置和通用排队策略维持原值。

## 东莞 R9 与 Tartu R8

[双城 24 项当前片流入重建](city_reconstruction/README.md) 提供独立启动、查询、恢复与交付入口。
仅接入两城封存的 p5_p15 四频，TimeE 六输入四输出与 STAEformer、STID 的 I2I 逐采样配对。

[Tartu 日级补充测试](tartu_day/README.md) 只读 R8 两个测试日和三份原主权重。

## 芝加哥与 Tartu R8

[GPU4 四频当前片重建](city_reconstruction/README.md#gpu4-芝加哥与-tartu-535--20261231t1434z)
批次 `20261231T1434Z` 使用两个城市各自的 p5_p35 正式包，独立拟合 24 项。
仅 Tartu day 测试读取预先封存的 10 份新观测。两城共用全程四卡上限。

## 宣城跨主干 four

[独立批次配置](configs/cross_backbone.json) 对应 GPU4 上的 `xc26_cross4_20270101T0852Z`。
从 main `cdb796f3b789cc3b0b3245ffdbb12b0a586a90ec` 迁移输入核验、FP64 加权中位数与三角域求解、
four 双路更新和逐采样评分。对照交付版本为 `5b95b4f45c17fc54a51b9b16487472ac92c773ec`。
本入口固定宣城 p5_p15、四频、训练采样与模型种子 42、评估采样 42–46。
三主干均以自身原生配置独立建立 T/H/L/R。原任务与 TimeE 的入口、配置和模型保持原样。

`model/cross_backbone.py` 将四个状态 MLP 与速度计数门控接入每个主干。
STAEformer 和 STID 分别保留整数星期和星期分数作数值层日历通道，显式整数索引查身份表。
STAEformer 使用仓内全网 FP32 SDPA 路径和 12 片混合头。GWN 使用原有向三支撑。
H/L 只在各自 703 路监督和选轮，R 仅编码前 11 片。物理四态 raw 与 final 等权 MAE 的权重依次为 0.5 和 1。
主副同次验证选最早赢家。每条件按 T 标定，以 P 为修正基底，Q 为唯一完整终点。

验证干预分开核对输入接线和学成后的响应。R 的独立输出须严格不变。
若 STAEformer 低流量专家主轮响应为零且四个值编码器与门控输入权重均降至 FP32 最小正规数以下，
保留零响应并对每个验证窗复核，同时核验六通道实参、主干收到的表示、原始初始化响应与主轮权重。
记录为失去观测敏感性，禁止换轮或重训。无法解释的零响应阻止测试开放。

在本工作树和本机 TrafficFlow 环境中，使用下列独立入口。启动脚本先核对 CPU2 导出，进程内以已挂载的
CPU2 根读取宣城发布包与保存大文件，保留本机 TMP 根上的控制与 UUID 锁。控制器、训练与测试共用
一个批次记录，全程最多四个物理 UUID，禁止共享忙卡。调度器无自动提交或推送。

```bash
bash MSTT/cross_backbone/launch.sh run
bash MSTT/cross_backbone/launch.sh status
bash MSTT/cross_backbone/launch.sh resume
```

控制记录在 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/<批次>/`。控制器日志、进程令牌和回执位于
`task_runtime.task_dir(<批次>)` 下的 controllers、attempts 和 receipts。恢复前核对实际 PID、启动时间和锁。
同身份续跑以原子 last 为提交边界，比对主副权重摘要、历史、优化器、计划与随机状态。
若修复了兼容的实现，先复审并单独提交，再以 `resume --repair "修复及影响范围"` 登记版本。
任务失败保留原件和日志。实质改变已封存科学内容时须隔离失效代次，禁止覆盖或直接重用其开测凭据。

联合代次在 `xuancheng26/training_results_3s/audits/mstt_cross_backbone/<批次>/products/report/all/g01_*`。
plan 含完整清单和配置。validation 记录验证回放、标定轨迹和真值，seal 记录角色来源、主轮与参数。
全部验证和归档核验完成后才写 test/opening.json 及解码测试数据。每项原生末片终评结束后立即复算、
发布并按完整目录验收到 CPU2。联合评分从落盘预测和真值重读，保留历史 I2I 的标量证据边界。
报告在 `analysis/mstt_cross_backbone/report/<批次>/g01_test/REPORT.md`。
