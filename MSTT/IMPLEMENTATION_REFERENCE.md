# MSTT implementation reference

This file is not normative and not required reading. The code and
[AGENTS.md](AGENTS.md) win when they disagree. Read a section only when the
current task touches that implementation. Nothing here authorizes training,
an audit, a smoke run, or a change to the Temporal Mix E research baseline.

The parent JSON `configs/time_decomposition/tod_jointhour.json` still stores
an absolute `output_root`. `MSTT/train.py` rewrites `output_root` from
`data_root.output_root()` before publication. Do not copy that absolute path
into new configs.

## Model variants still in this tree

`tsf_mode` defaults to `shared`: one T→S→FFN block. `flow_stock_parallel`
keeps the same embedding and adds a second block. `blocks.0` / `head` predict
inflow and outflow. `blocks.1` / `stock_head` predict the two accumulation
states. The existing projection reads the flow block's last step plus the
concatenated four raw channels. The mode is limited to `All2All` or
`AllSpC2All`, a 12-step reconstruction, and `conservation_mode=projected`.

`forecast_horizon=1` (`MSTT/data/forecast.py`) keeps the published
reconstruction windows and reads the next full slot as the label. `paired_h1`
scores only forecast slots 23–287. The default horizon is 0, which leaves
last-observed reconstruction unchanged. Configs live under
`configs/adaptive32_forecast_h1/`. Launcher: `MSTT/run_ad32_forecast_h1.py`.

The speed/count gate reads `all_sp_c`. The two auxiliary channels are not
value features. They produce

```text
g = 2 * sigmoid(Linear(32, 32)(SiLU(Linear(2, 32)(aux))))
```

The last linear layer is zero-initialized, so `g = 1` at initialization. The
product is applied before the identity concat.
`embedding_dropout_scope=base` drops that concatenation once. `value_only`
drops only the gated value and requires concat. `full` leaves the base
concatenation undropped, appends the adaptive embedding, and applies the same
dropout once. A saved config that omits the field is `base`. Conservation
still corrects the four outputs and does not treat `g` as a physical quantity.
`state_aux_gate_independent_mlp` keeps the multiplication and replaces only
the auxiliary map: separate `Linear(1, 8) → SiLU → Linear(8, 8)` MLPs, then
one zero-initialized `Linear(16, 32)`. `state_aux_gate_split_mlp` configs stay
rejected. Gate config: `configs/all_sp_c_state_aux_gate_d128_projected_all.json`,
experiment id `state_aux_gate_d128_projected_all`. Do not resume it from a
four-channel checkpoint. `run_all_sp_c_state_aux_gate.sh` is the `p10_p20`
launcher.

`ad32_tsf_io_gate` adds one shared sigmoid around the single TSF block,
`Hout = H0 + G * (H1 - H0)`. It is off in older configs.
`ad32_joint_obs_lower_projection` keeps that block and projects each road onto
`a·y=0` and `y >= max(0, observed last-step states)`. Both switches default
off, so an older checkpoint still loads without those parameters. Configs:
`configs/ad32_io_joint/`. Launcher:
`MSTT/run_ad32_io_gate_joint_projection.py`.

`conservation_mode` is `none`, `soft`, or `projected`. Soft and projected are
All2All or AllSpC2All losses, not extra backbone branches. Projected loss is
the four-state final error plus `projection_raw_loss_weight` times the
pre-projection error plus `projection_consistency_weight` times the
pre-projection conservation MAE. The live projected configs use raw weight 0.5
and consistency weight 0. `projection_supervision` is `all`. The default error
is raw-scale MAE. `mse_raw` uses squared error for the two supervised terms and
still selects the checkpoint by validation inflow MAE.

Program paths that are not the research baseline:

| Path | Config | What it changes |
| --- | --- | --- |
| CLI default | `configs/default.json` | Joint value linear, shared TSF, flatten head, `d_model=128`, adaptive 64 |
| Four-state control | `configs/experiment_A_separate_value_mlp_projected.json` | Four value MLPs, shared TSF, projection. Experiment id `separate_value_mlp_projected` |
| Speed/count gate | `configs/all_sp_c_state_aux_gate_d128_projected_all.json` | Gate on the four value MLPs, `d_model=128` |

`ffn_hidden_dim=176` is copied from the frozen run. Do not recompute it from
`d_model`. Sparse spatial attention stays registered in `SPATIAL_ATTENTION`
and is not the E default.

## Representation and pretraining

`time_layout` defaults to `tod_dow` in code. The five replacements trained by
`MSTT/run_time_decomposition.py` are A `tod_daytype`, B `hour_daytype`,
C `joint_slot`, D `joint_hour`, and E `tod_jointhour`. Configs are
`MSTT/configs/time_decomposition/`. Each replacement emits 16 channels.
`MSTT/time_tables.py` indexes JointHour as `day_type * 24 + slot // 12`.
Day type comes from `analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv`
on each window as `day_type`. The historical `tod_dow` layout does not read it.
Replacement tables use an isolated generator. The caller still burns the same
global TOD and DOW draws Adaptive32 used, so the block, head, and adaptive
table start from the same state across A–E and Adaptive32. The node table does
not, because those draws are consumed in a different order. Only E is the
research baseline.

Adaptive index modes, all off unless the config selects them:

- `relative_position` (default): `[12, N, 32]` or the width in that config.
  Old checkpoints load with `strict=True`.
- `road_dow_tod`: `[2016, N, 32]` at `day_of_week * 288 + time_of_day`.
  Config `configs/road_dow_tod/road_dow_tod32.json`. Entry
  `MSTT/run_road_dow_tod32.py`. Monitoring `MSTT/road_dow_tod.py`. Audit
  `analysis/mstt_road_dow_tod32/`.
- `road_tod`: `[288, N, 32]`, shared across weekdays, no DOW table. Config
  `configs/road_tod32/road_tod32.json`.
- `fixed_zero_tail_dim`: Value32 | NID32 | zero 32. The only identity is
  `embedding.node_embedding.weight[N, 32]`. Config
  `configs/nid32_zero32/nid32_zero32.json`. The paired launcher is
  `MSTT/run_road_tod32_nid32.py`. Audit `analysis/mstt_road_tod32_nid32/`.

`pretrain_id_axis` defaults to `none`. `week` and `road` are separate runs
under `configs/id_pretrain/`: Value32 from the gate, one 16-d table, no zero
padding. The week table is `day_of_week * 288 + time_of_day`. Adaptive
embedding, separate TOD/DOW, experts, the TSF gate, and the joint lower bound
stay off. FFN64 and FFN96 copies differ only in `ffn_hidden_dim` and
`experiment_id`. Launcher `MSTT/run_id_pretrain.py`. Audits
`analysis/mstt_id_pretrain/` and `analysis/mstt_id_pretrain_ffn96/`.

`road_week` is the joint NID16+TOW16 model in `MSTT/joint_identity.py`, config
`configs/id_joint/`, launcher `MSTT/run_id_joint.py`, audit
`analysis/mstt_id_joint_audit/`. `staged_nid_tid` is the two-stage NID then
TID run in `MSTT/staged_identity.py`, configs
`configs/id_pretrain/staged_nid_d80_ffn160_{a_nid,b_tid}.json`, launcher
`MSTT/run_staged_nid_tid.py`, audit `analysis/mstt_staged_nid_tid_d80_ffn160/`.
Stage B loads the same-frequency stage-A best-by-inflow checkpoint with
`strict=True`, freezes the road table, and does not use `strict=False`.

Adaptive capacity configs under `configs/adaptive_capacity_heterogeneity/`
keep the gate and change adaptive width and `d_model`. The inflow-statistics
embedding is off unless that config turns it on. Widths 0, 8, and 16 finished
on `p5_p15`; their metrics are in `TRAINING_RESULTS.md`, and those twelve
result directories were removed from the data disk on 2026-12-08. The configs
remain. `configs/ffn_capacity/adaptive32_ffn128.json` and
`adaptive32_ffn256.json` copy Adaptive32 and change only that width.

Road-class experts (`MSTT/run_ad32_road_class_experts.py`,
`configs/road_class_experts/`) are a separate family. Their classes come from
the train-only inflow deciles in `shared/road_classes/road_inflow_decile4_v1.npz`.
Value, FFN, and head switches default off.

## Training, monitoring, and compatibility

Train windows for the fixed package are
`training_data_3s/datasets/fixed_uniform/sampling_seeds/seed_42/flow/window_data/{rate}/{split}/{date}/{state}.npz`.
`--dataset-id` selects `training_data_3s/datasets/<dataset_id>/`. A variable
dataset keeps its own input scaler. The shared scaler, split, and node order
are in `training_data_3s/shared/`. The graph is
`training_data_3s/graph/r_graph.npz`, with `adjacency[u, v] = 1` meaning
traffic moves from road `u` to road `v`.

Results go to
`training_results_3s/datasets/<dataset_id>/physical_<version>/MSTT/in_<input>__out_<target>/<observation_key>/<experiment_id>/seed_<model_seed>/<run_id>/`.
`seed_<model_seed>` is the initialization seed. `--experiment-id` defaults to
`baseline`; a projected run with that default is stored as
`conservation_projected`. A new run gets its own `run_id`. Historical 3s runs
without a physical version are under `legacy_unknown`.

`monitor_enabled` collects the former levels 1–4 together under
`<run_dir>/monitoring/`. False leaves the historical logs. A legacy
`monitor_level` of 0 stays off and 1–4 turns the switch on; the resolved
collection level is then 4. Monitoring does not select the checkpoint.
`clip_grad_norm` 0 leaves gradients unchanged and only reads their L2 norm.
While monitoring is on, trained epochs also write
`monitoring/update_samples.csv`, `update_modules.csv`, `update_samples.jsonl`,
and `monitoring/moment_lags.csv`. `steps.jsonl` remains the per-batch ledger.
Monitoring off does not allocate those buffers.

`input_normalization_mode` defaults to `zscore` and keeps the stored NPZ.
`mixed_sqrt_log_zscore` rebuilds the six `all_sp_c` channels from `x_raw`
inside MSTT only. `fixed_divisor` uses `x_raw / input_scale_divisors`. Neither
refits the published scaler or enters the baseline loaders.

Every new training run keeps two winners from the same validation pass.
`best_checkpoint.pt` is the lowest validation inflow MAE when the task predicts
inflow. `best_by_loss_checkpoint.pt` is the lowest validation training
objective. A finished run writes `checkpoint_comparison.json` and then removes
`last_checkpoint.pt`. Older completed runs stay on the previous file set.

Inert fields dropped at read time, while `attention_layout` stays
`factorized_ts`, include `history_fusion_mode=none`,
`temporal_aux_enabled=false`, joint-attention defaults,
`backbone_mode=shared`, `state_context_sharing=independent`,
`state_node_sharing=independent`, and `fusion_mlp_hidden_dim` on a flatten
head. A saved config that explicitly selects a removed structure must fail.

## Audits

Final audit deliverables stay in the existing `analysis/<audit_name>/`
directory of the executing checkout. Training checkpoints stay on the data
disk. These directories are historical or task-specific records, not a menu
of jobs to start:

- Time layouts A–E: `analysis/mstt_time_decomposition/`.
- Published Temporal Mix E run identities used by a later audit:
  `analysis/mstt_spatial_qkvo_functional_sharing_audit/report/cpu2/cpu2-e-qkvo-functional-sharing-20261212/identity.json`.
  `TRAINING_RESULTS.md` does not record E metrics. Do not invent an MAE.
- Representation and expert audits that study E, and are not a second E model:
  `analysis/mstt_e_representation_expert_audit/`,
  `analysis/mstt_expert_specialization_audit/`,
  `analysis/mstt_time_expert_spatial_audit/`.
- Other finished audits stay in their own `analysis/mstt_*` directories.

## Historical index

These are not the default control, and several cannot be trained or loaded
from the current tree. Metrics and run ids that were copied out are in
[TRAINING_RESULTS.md](TRAINING_RESULTS.md). Do not put removed modules back
in order to reload an old checkpoint.

- Retired as training paths: four independent TSFs, the shared-TSF MLP head,
  history fusion, temporal auxiliary losses, and the other finished branches
  named in `TRAINING_RESULTS.md`.
- The road-width-4 full-context independent TSF stopped on 2026-11-16 at
  epochs 63, 40, 38, and 28, with no test metrics and no queued continuation.
- Adaptive widths 0, 8, and 16 on `p5_p15` finished; the result directories
  were removed from the data disk on 2026-12-08 after the metrics were copied.
- `MSTT/run_ad32_p5_p35.py` and `analysis/mstt_ad32_p5_p35/` record the
  Adaptive32 D configuration on `p5_p35`. The four runs are finished.
- Adaptive0 pretraining (`run_temporal_mix_e_adaptive0.py`) and Stage 2
  ST24/PE8 training (`run_temporal_mix_e_stage2.py`) are not in this checkout.
  Do not describe them as entry points here. Their reports, where committed,
  stay under `analysis/mstt_temporal_mix_e_adaptive0_nid_audit/` and
  `analysis/mstt_temporal_mix_e_stage2_audit/`.

Historical record, not verified as currently trainable from this file alone:
per-scheduler CPU and GPU concurrency, memory floors, and host mount notes that
used to live in `MSTT/AGENTS.md`. Use the launcher that belongs to the task,
and the root path rules, instead of those old numbers.
