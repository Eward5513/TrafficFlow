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

## SPA8

The [four-frequency runner and audit protocol](../analysis/mstt_spatial_proxy_attention_audit/README.md)
use `configs/spatial_proxy_attention/spa8.json`. This is the Temporal Mix E
experiment with its spatial slot replaced by a last-step readout and two
rectangular attention stages. The selector is `--spatial-attention spa
--spatial-proxy-num 8`. Use the dedicated runner for the formal GPU4 matrix.
Its scoped CPU2 task and mapped-cache paths preserve the machine's shared
UUID locks. Legacy global and sparse checkpoints may omit the proxy count.
The default config and research control remain unchanged.
