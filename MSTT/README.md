# MSTT

[GPU1 C1078 原道路对齐复验](../analysis/mstt_temporal_mix_e_rep_audit/c1078_aligned/README.md)
使用独立入口 `bash MSTT/run_c1078_aligned.sh all`。只训练四频对齐版。旧 C1078 和 TimeE 按固定运行号只读核验。

[GPU1 PosGen96 四频训练和配对审计](../analysis/mstt_temporal_mix_e_rep_audit/posgen96/README.md)
使用独立入口 `bash MSTT/run_posgen96.sh all`。NR、NTR 逐位置生成 Adaptive32，
C750、C1078 按训练目标均流恢复独立槽。默认模型配置不变。

GPU1 的 [NID16 生成 Adaptive32 四频训练及审计](../analysis/mstt_temporal_mix_e_rep_audit/nidgen96/README.md)
使用独立入口 `bash MSTT/run_nidgen96.sh all`。模型默认关闭生成模式。


> 新正式任务沿用完整实验目录，训练写入 `training/seed_<model_seed>/<run_id>/`，单实验审计写入 `audit/<审计名>/<批次ID>/<代次ID>/`。下文旧布局及统计为历史记录，恢复按锁定的原路径。原件分别验收到 CPU2，每次结束更新本工作树索引。常规交付只含 Markdown 报告与索引，另行授权的审计原件例外见[归档与恢复说明](../analysis/EXPERIMENT_DELIVERY.md)。不自动推送。

For the four-frequency C0–C3, A48, A56, ST and Full study, see the
[Share96 controller, environment and evidence protocol](../analysis/mstt_temporal_mix_e_rep_audit/share96/README.md).
From the configured repository root, `bash MSTT/run_rep_learning_auto.sh all`
registers one detached batch. Check it with `bash MSTT/run_rep_learning_auto.sh status`.

MSTT is the project backbone: one temporal attention, one spatial attention,
and one SwiGLU. Finished experiments that are no longer trained from this
tree are recorded in [TRAINING_RESULTS.md](TRAINING_RESULTS.md).

`configs/default.json` is the program default used by the CLI when no other
config is passed. The current research parent and control is Temporal Mix E,
`configs/time_decomposition/tod_jointhour.json`. See [AGENTS.md](AGENTS.md).
Other layouts and schedulers are in
[IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md), which is not the
research baseline.

For the four GPU3 runs with NID32, ST24, PE8 and a 112-wide backbone, see
[training, publication, paired audit and recovery](../analysis/mstt_temporal_mix_e_stage2_w112_audit/README.md).

The [GPU4 representation study](../analysis/mstt_temporal_mix_e_rep_audit/README.md)
uses those same four experiment IDs alongside four D96 runs initialized with
frozen Adaptive0 node and calendar embeddings. Use its single batch launcher
for both arms. Never dispatch the overlapping D112 jobs from both queues.

The [GPU4 D80 study](../analysis/mstt_temporal_mix_e_rep_audit/README.md#stage-2-d80)
uses `bash MSTT/run_temporal_mix_e_rep_d80_gpu4.sh` for four fresh full-training runs.
Only the independent time table changes to `tod_only`. The ST16 lookup still uses
48 official work/rest hours. The old two-arm launcher keeps its original batch.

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

## Temporal-mix E 第二阶段

ST24 + PE8 用静态单频道路类别与官方工作日/休息日小时相交，再拼接窗口位置表。调度矩阵为五个候选乘四个 5%–15% 波动渗透率数据集。每个任务从头训练，按同频 Adaptive0 最佳流入 checkpoint 的 20 次 KMeans 共识绑定道路映射。正式入口、CPU2 归档、结果口径与恢复命令见 [第二阶段操作说明](../analysis/mstt_temporal_mix_e_stage2_single_frequency/README.md)。
