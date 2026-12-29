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

## 局部观测修正

[TimeE 四状态约束与冻结校准](../analysis/mstt_observation_correction/counts/README.md)
由独立入口 `MSTT.run_count_projection` 调度，固定 B、C、D 各四频。

[GPU4 逐点校准的 144 个训练任务](../analysis/mstt_observation_correction/local_calibration/README.md)
由 `MSTT.run_local_observation_calibration` 独立调度。冻结 A、C 与 Temporal Mix E，
每个目标槽只读当前道路的离线量，按五采样验证封存后再生成测试包。

## TimeE 30min 守恒权重

独立入口 `python -B -u -m MSTT.run_projection_30min --detach` 只在 GPU4 指定工作树运行。
按本机 Bash 配置设置 `TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"` 并导出。
[配置](configs/observation_correction/projection_30min.json) 只覆盖 Temporal Mix E 的投影权重与实验身份。
A 使用 identity 并跳过整个投影层，B 均分，C 使用 4 个全局 logits。三组保留 projected
双项监督和末轮。旧配置缺少 projection_weights 时为 dynamic。D 只读复用 matrix.controls 的 30min TimeE。

CPU2 输出根的 `xuancheng26/training_results_3s/operations/mstt_observation_correction/timee_projection_30min_gpu4_v1/`
内查看 controller.log、status.json、attempts、receipts 和 exit.json。原控制器退出后加 `--resume` 接管。
调度器按 UUID 锁派发三项训练，各自完成后立即发布验收。共享窗口优先只读复用核对过源文件摘要的映射。
主轮从原始四态重算，沿用 E 的 FP32 尺度往返。仅在第 100 轮没有测试读数时冻结该权重补评。
联合原件和交付回执按[归档规范](../analysis/EXPERIMENT_DELIVERY.md)登记，报告由执行人复核后本地提交。
批次成功退出后，使用 `python -B -u -m analysis.mstt_observation_correction.projection_30min`
从已封存的汇总和回执整理终稿。此命令只更新报告、索引与交付记录，在批次操作目录的
`review.json` 中保留初稿和终稿摘要。补交初稿后可用同一命令恢复终稿，无需重新评分。

## TimeE 动态守恒权重辅助监督

[独立矩阵及操作说明](../analysis/mstt_observation_correction/projection_aux/README.md)
给四频 TimeE 增加两种在线教师。仅新入口设置 `projection_aux`，原模型和验证选轮不变。

## GPU1 有符号守恒投影

[操作与口径](../analysis/mstt_observation_correction/signed_projection/README.md)。
`MSTT.run_signed_projection` 独立调度四频 A–D，按同频原始 TimeE 生成配置。
`projection_weights=signed` 对四输出中心化，方向监督只注入投影 MLP，验证封存后才做测试校准审计。

## GPU2 宣城 TimeE 逐步消融

[矩阵](configs/observation_correction/stepwise.json) 对每个频率先按确定的顺序从头训练
I2I、All2I、All2All、AllSpC2All，再与原版投影 TimeE 主轮配对。
[执行与验收说明](../analysis/mstt_observation_correction/stepwise/README.md) 包含固定 UUID、
单输出归档、接管和分频审计。此入口只在获授权的观测矫正工作树使用。
