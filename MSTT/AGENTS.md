# MSTT instructions

MSTT is this project's backbone, not a port of a published model. It reuses
`reimplementation/common/` for windows, metrics, and the five-seed evaluation
protocol. Model math stays in `MSTT/model/`.

Finished experiments that are no longer a training path are recorded in
`MSTT/TRAINING_RESULTS.md`. Do not put their modules, configs, or launchers
back in order to reload an old checkpoint. A saved config that explicitly
selects a removed structure must fail. Inert leftover fields on a live
checkpoint (`history_fusion_mode=none`, `temporal_aux_enabled=false`, joint
attention defaults while `attention_layout` stays `factorized_ts`,
`backbone_mode=shared`, `state_context_sharing=independent`,
`state_node_sharing=independent`, and `fusion_mlp_hidden_dim` on a flatten
head) are dropped at read time. Live weights still load with `strict=True`.

## Current paths

Three configs share one TSF. Do not change the optimizer, loss weights,
default model, or data definition while editing them.

| Path | Config | Structure |
| --- | --- | --- |
| Default | `configs/default.json` | joint value linear, one shared TSF, flatten head |
| Four-state control | `configs/experiment_A_separate_value_mlp_projected.json` | four value MLPs, one shared TSF, flatten head, conservation projection |
| Speed and count gate | `configs/all_sp_c_state_aux_gate_d128_projected_all.json` | four value MLPs, 32-d gate from speed and observation count, same TSF, flatten head, projection |

`tsf_mode` defaults to `shared`, one T→S→FFN block. `flow_stock_parallel` keeps that embedding and runs a second block: `blocks.0` / `head` predict inflow and outflow, `blocks.1` / `stock_head` predict the two accumulation states, and the existing projection reads the flow block's last step plus the concatenated four raw channels. It is limited to `All2All` or `AllSpC2All`, a 12-step reconstruction, and ordinary `conservation_mode=projected`. A parallel probe records each branch activation once. `ffn_capacity.jsonl` then has one row per branch (`branch`, `block`); shared rows stay one per probe. `gradient_by_stage` stores raw and final 2×2 group gradient norms on the two FFN output weights.

The same gate config is reused across frequencies and penetrations by passing
that dataset id and its observation key. `p5_p15` does not reuse the
`p10_p20` scaler, vehicle lists, or checkpoints.
`forecast_horizon=1` is the next-slot protocol in `MSTT/data/forecast.py`.
It keeps the published reconstruction windows and reads the next full slot as
the label. `paired_h1` scores only forecast slots 23–287 so the direct model
and the frozen-reconstruction predictor see the same targets. The default
horizon is 0, which leaves last-observed reconstruction unchanged.
`ad32_tsf_io_gate` adds one shared sigmoid gate around the single TSF block,
`Hout = H0 + G * (H1 - H0)`, with the gate off in every older config.
`ad32_joint_obs_lower_projection` keeps that block unchanged and projects each
road onto `a·y=0` and `y >= max(0, observed last-step states)`. The two
switches default off, so an older checkpoint still loads without those
parameters or the lower bound.
`run_all_sp_c_state_aux_gate.sh` launches the four `p10_p20` datasets.
`MSTT/run_ad32_p5_p35.py` runs the same Adaptive32 D configuration on the four
`p5_p35` frequencies. It leaves the IO-gate queue alone and starts a job only
after that queue has no pending launch and the chosen GPU has no compute process.
The four finished runs are recorded in `TRAINING_RESULTS.md` and
`analysis/mstt_ad32_p5_p35/`.
`MSTT/run_ad32_road_class_experts.py` trains four hard-routed road-class
experts on the `p5_p15` frequencies. The classes come from the train-only
inflow deciles in `shared/road_classes/road_inflow_decile4_v1.npz`. Value, FFN,
and head switches default off, so an older checkpoint still builds the shared
modules. The scheduler waits until every live foreign queue has no job left to
place, then takes one idle GPU per run.

```text
Input [B, 12, N, C]
  default and four-state control: value 32 + road 16 + TOD 8 + DOW 8
  gate: the same 32-d value after the product with g
  concat base embedding 64
  concat adaptive embedding 64
  temporal attention, residual + RMSNorm
  global spatial attention, residual + RMSNorm
  SwiGLU FFN, residual + RMSNorm
  flatten head
  output [B, N, C_out]
```

`num_layers` is 1. `attention_layout` is `factorized_ts`: `attention_order`
is `TS` and `ffn_placement` is `after_spatial`. QK-Norm, temporal RoPE, and
pre-RMSNorm stay on. Sparse spatial attention remains registered in
`model/attention.py::SPATIAL_ATTENTION` and is not the default.
`ffn_hidden_dim=176` is copied from the frozen run. Do not recompute it
from `d_model`.

The default value embedding is one `Linear(C_in, 32)`. The four-state
control and the gate use one `Linear(1, 8) → SiLU → Linear(8, 8)` per state,
concatenated to 32. The four-state control's experiment id is
`separate_value_mlp_projected`. The gate reads `all_sp_c`: the four states plus uncapped
`average_speed_raw` (km/h) and `speed_observation_count`. Those two channels
are not value features. They produce

```text
g = 2 * sigmoid(Linear(32, 32)(SiLU(Linear(2, 32)(aux))))
```

The last linear layer is zero-initialized, so `g = 1` at the start and the
product is applied before the road, TOD, and DOW concat.
`embedding_dropout_scope=base` then drops that whole concatenation once.
The capacity configs under `configs/adaptive_capacity_heterogeneity/` keep that
gate and change only the adaptive width, `d_model`, and, for
`state_aux_gate_adaptive32_inflow_heterogeneity32_projected_all_monitor`, a
train-only inflow statistics embedding. Daily and hourly inflow mean/std are
read from `training_data_3s/shared/inflow_statistics/`. The module is off unless
the config turns it on, so older checkpoints still load with `strict=True`.
`ffn_hidden_dim` stays 176 in the default and the capacity configs. The adaptive widths 0, 8, and 16 finished on p5_p15; their five-seed metrics are in `TRAINING_RESULTS.md`, and those twelve result directories were removed from the data disk on 2026-12-08. The configs stay in `configs/adaptive_capacity_heterogeneity/`. `configs/ffn_capacity/adaptive32_ffn128.json` and `configs/ffn_capacity/adaptive32_ffn256.json` copy Adaptive32 and change only that width, to 128 and 256.
`pretrain_id_axis` defaults to `none` and keeps that layout, including zero-filled disabled concat slots. `week` and `road` are separate pretraining runs: Value32 from the speed/count gate, one 16-d table, and no zero padding. The week table is indexed by `day_of_week * 288 + time_of_day`. The road table is the only node table. Adaptive embedding, separate TOD/DOW, experts, the TSF gate, and the joint lower bound stay off. Configs are `configs/id_pretrain/week16_value32_tsf48.json` and `road16_value32_tsf48.json` (FFN64), and the `_ffn96` copies that change only `ffn_hidden_dim` (96) and `experiment_id` (`pretrain_{week,road}16_value32_tsf48_ffn96`). Identity validation accepts `ffn_hidden_dim` 64 or 96; the structure check reads the width from the resolved config. `MSTT/run_id_pretrain.py --batch ffn64|ffn96` launches a batch with its own operations directory (`mstt_id_pretrain`, `mstt_id_pretrain_ffn96`) and audit directory; a batch only accepts runs whose saved experiment id, axis, and FFN width match, and the FFN96 batch also requires every epoch's lookup reconciliation to be `ok`. `support_counts.npz` keeps `history_hits` on the model's own identity axis (week: 2016 week slots; road: 1406 roads, windows x 12 history steps per epoch), plus `identity_axis`, `week_*` calendar counts (week runs only), and `road_*` train statistics. `flush_identity_epoch` checks shape, axis, and counts before comparing and writes `lookup_epoch_log.jsonl`; identity tables are also saved every 10 epochs. The FFN96 batch clusters with `analysis/mstt_id_pretrain/cluster_multik.py` (K = 1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, real-member representatives for every K) and replaces rows with `intervene_multik.py`; `report_ffn96.py` writes `analysis/mstt_id_pretrain_ffn96/`. `ffn64_reference.py` repeats the multi-K steps on the four finished FFN64 week checkpoints. Clustering and frozen replacement write under the data-disk operations directory, with the summary report in `analysis/mstt_id_pretrain/` (round 1) and `analysis/mstt_id_pretrain_ffn96/` (round 2).
`adaptive_embedding_index_mode = road_dow_tod` replaces the Adaptive32 `[12,N,32]` table (road x relative window position) with a free `[2016,N,32]` table gathered at `day_of_week*288+time_of_day` of every history step (Monday 00:00 = 0, Sunday 23:55 = 2015; same parameter name `adaptive.adaptive_embedding`, 168x the parameters; the default `relative_position` loads old checkpoints with `strict=True`). Init is independent uniform per element with the Xavier bound of the original `[12,N,32]` tensor, drawn from an isolated CPU generator seeded with `identity_init_seed`; the global RNG is advanced like the old table so every shared module initialises bit-identically. Config `MSTT/configs/road_dow_tod/road_dow_tod32.json` (experiment id `state_aux_gate_road_dow_tod32_projected_all_monitor`) differs from `adaptive32.json` only in the mode, `identity_init_seed` and the id. `MSTT/road_dow_tod.py` writes `monitoring/road_dow_tod/` (lookup support in three units, a fixed stratified cell trajectory, AdamW displacement checks, init table with SHA256). `MSTT/run_road_dow_tod32.py` (ops/audit name `mstt_road_dow_tod32`) is the persistent four-card scheduler: trainings and GPU audit items share a hot-reloadable `limits.json` (train+GPU audit 4, 1 GPU shard per logical task, static/semantic/replay concurrency 2/2/4, CPU audit 2); audits (`analysis/mstt_road_dow_tod32/`: `static` three-way ANOVA, `semantic` probes, frozen `replay` interventions) are dispatched from `plan.py` when a run finishes, and `report.py` writes the Chinese `REPORT.md` and tables into `analysis/mstt_road_dow_tod32/report/`. The change confounds the index, the parameter count and the loss of the relative-position prior.

`time_layout` (default `tod_dow`) replaces the TOD8+DOW8 block with one of five 16-d layouts trained by `MSTT/run_time_decomposition.py`: `tod_daytype` (A), `hour_daytype` (B), `joint_slot` (C), `joint_hour` (D), `tod_jointhour` (E). Configs are `MSTT/configs/time_decomposition/`. The day type is the official work/rest label from `analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv`, carried on each window as `day_type`; the historical layout does not read it. The replacement tables use an isolated generator, and the global RNG is advanced by the same TOD and DOW draws Adaptive32 used, so the block, head and adaptive table start from the same state across A–E and Adaptive32. The node table does not, because those draws are consumed in a different order. The queue keeps one of its own jobs on a card. A card that already has another process is eligible when free memory covers the 7500 MiB training footprint and leaves 2048 MiB.

`tod_jointhour` can also drop Adaptive32. `MSTT/configs/temporal_mix_e_adaptive0/tod_jointhour_adaptive0.json` (experiment id `state_aux_gate_tod8_jointhour8_adaptive0_pretrain`) copies the finished time-mix E config and changes the width only: `use_adaptive_embedding` is false, `adaptive_embedding_dim` is null, and `d_model` is 64. Value32, NID16, TOD8 and JointHour8 stay. No adaptive parameter is created and no zero tail is concatenated. `ffn_hidden_dim` stays 176, so the SwiGLU maps are 64→176 and 176→64. Four heads give head dimension 16. The flatten head is 768→4 and the projection MLP is 68→32→4. `MSTT/run_temporal_mix_e_adaptive0.py` reads `jobs.json` and gives each job an empty GPU. The local list is p5_p15 at 2h and day. Its operations directory is `mstt_temporal_mix_e_adaptive0`.

`tod_jointhour` can also drop Adaptive32. `MSTT/configs/temporal_mix_e_adaptive0/tod_jointhour_adaptive0.json` (experiment id `state_aux_gate_tod8_jointhour8_adaptive0_pretrain`) copies the finished time-mix E config and changes the width only: `use_adaptive_embedding` is false, `adaptive_embedding_dim` is null, and `d_model` is 64. Value32, NID16, TOD8 and JointHour8 stay. No adaptive parameter is created and no zero tail is concatenated. `ffn_hidden_dim` stays 176, so the SwiGLU maps are 64→176 and 176→64. Four heads give head dimension 16. The flatten head is 768→4 and the projection MLP is 68→32→4. `MSTT/run_temporal_mix_e_adaptive0.py` reads `jobs.json` and gives each job an empty GPU. The committed list is p5_p15 at 30min and 1h. Its operations directory is `mstt_temporal_mix_e_adaptive0`. It does not queue 2h or day. `analysis/mstt_temporal_mix_e_adaptive0_nid_audit/` reads those published runs and writes a provisional NID16 road classification. The training scheduler does not launch it. The default scope is 30min and 1h (`two_frequency_provisional`). Heavy arrays stay under `audits/mstt_temporal_mix_e_adaptive0_nid_audit/` on the input root; the repository report keeps the Chinese write-up and the road-class maps.

`adaptive_embedding_index_mode = road_tod` (Group A, config `MSTT/configs/road_tod32/road_tod32.json`, experiment id `state_aux_gate_road_tod32_projected_all_monitor`) uses a free `[288,N,32]` table gathered at the time of day of every history step (shared across dates and weekdays, no DOW parameter, lookup or placeholder: `use_dow=false`, `dow_embedding_dim=0`; 12,957,696 parameters, same parameter name `adaptive.adaptive_embedding`; same init rule as `road_dow_tod`). Layout Value32 | NID16 | TOD16 | RoadTOD32, d_model 96, FFN176, full monitoring via `MSTT/road_tod.py` (`monitoring/road_tod/`). `fixed_zero_tail_dim` (Group B, config `MSTT/configs/nid32_zero32/nid32_zero32.json`, experiment id `state_aux_gate_nid32_zero32_projected_all`) appends a constant zero tail after the base dropout: Value32 | NID32 | zero 32, no TOD/DOW/TOW/adaptive modules, the only identity is `embedding.node_embedding.weight[N,32]` (44,992 parameters); monitoring is off except the light checks in `MSTT/nid_zero_tail.py` (first-batch NID gradient, first-update displacement, zero-segment max-abs on block 0, `monitoring/nid_zero_tail/`, init table with SHA256). Both configs validate their layout in `MSTT/config.py` (`_validate_road_tod`, `_validate_zero_tail`). `MSTT/run_road_tod32_nid32.py` (ops/audit name `mstt_road_tod32_nid32`) is the persistent eight-job scheduler (A and B x 30min/1h/2h/day, one GPU each, per-card lock, never preempts foreign processes) with a hard budget of 50 logical CPUs for scheduler, trainings, audits and report (global lease file, `sched_setaffinity`, BLAS thread variables from the lease, peaks in `resources.json`; `limits.json` is hot-reloaded). Audits live in `analysis/mstt_road_tod32_nid32/` (`static_a` two-way ANOVA of E0/E/E-E0, `static_b` NID32 spectra and NID16 comparability, `replay` frozen interventions per sampling seed and split for A, B and the D/RoadDowTod32 references, `report.py` Chinese `REPORT.md` and light CSVs); shards are merged only after coverage and denominator checks and metrics are recomputed from error sums.

`pretrain_id_axis = road_week` is the free joint NID16 + TOW16 model `joint_nid16_tow16_value32_tsf64_ffn176` (`MSTT/joint_identity.py`, `MSTT/joint_monitor.py`, `MSTT/run_id_joint.py`, config `MSTT/configs/id_joint/`, audit `analysis/mstt_id_joint_audit/`). Hidden = Concat(Value32 [0:32] from the Adaptive0 `state_aux_gate` four-state MLPs, NID16 [32:48] = `node_embedding.weight[1406,16]`, TOW16 [48:64] = `week_embedding.weight[2016,16]` at row `dow*288+tod` of every history step, real time rather than window position), one `embedding_dropout_scope=base` dropout on the 64-d concat, no NID/TOW MLPs, no TOD/DOW tables, Adaptive off. Both tables are separate Parameters (own storage, own isolated CPU generator, truncated normal std 0.02, `identity_init_seed` 42), both always trainable, no stage or freeze logic, no regularizer. Backbone is Adaptive0: d_model 64, 4 heads x 16, 1 layer, TS factorized, RoPE, QK-Norm, global spatial attention, SwiGLU FFN 176 after spatial, Flatten 768 -> 4, projected conservation (hidden 32, input 68). The embedding only needs value + NID + TOW = base width, so a later Value32 + NID16 + TOW16 + Adaptive32 (d_model 96) is a different config, not a different embedding. `override_identities(road=None, week=None)` swaps either table for frozen replay without touching the other. Monitoring lives under `monitoring/identity/{road,week,joint}/`: NID and TOW are never merged into one array (road counts in windows x 12 units per road; week counts in B x T units, with broadcast tokens x N reported separately); per-epoch reconciliation, tables (init, every epoch, best_by_inflow, best_by_loss, final) with SHA256, per-table gradient and AdamW update decomposition, four-state gradient conflicts per parameter group, Value/NID/TOW activation and input-gradient energy, Q/K/V per-input-group contribution, attention-pattern change, and road x time-of-day hidden-state ANOVA. Diagnostics read the model in eval mode under `fork_rng`, restore every `.grad` and parameter, and a failing diagnostic is written to `joint/diagnostic_errors.jsonl` instead of stopping the run; the per-epoch `model_snapshots/` allow every diagnostic to be recomputed offline. `run_id_joint.py` (ops/audit name `mstt_id_joint`) runs exactly 4 trainings (30min/1h/2h/day, p5_p15, one GPU each, same lock/older-queue/STOP rules as the staged queue, never preempts foreign processes) and then CPU-only audits `static -> screen -> full -> test` per frequency with dynamic CPU concurrency (default 2, 1 when the machine is busy, `AUDIT_THREADS` BLAS threads each); `analysis.mstt_id_joint_audit.report` writes the Chinese `REPORT.md`. Validation selects every K, rank, frequency count, and residual fraction; the test split only replays those choices.

`pretrain_id_axis = staged_nid_tid` is the two-stage NID -> TID experiment (`MSTT/staged_identity.py`, `MSTT/run_staged_nid_tid.py`, audit `analysis/mstt_staged_nid_tid_d80_ffn160/`). The model is fixed: 80-d concat of Value32 [0:32], NID16 [32:48] (`road[N,16]`), TID16 [48:64] (`week[2016,16]`, `dow*288+tod`), STID16 [64:80] (always zero, no parameters), `d_model=base_embedding_dim=80`, 4 heads x 20, `ffn_hidden_dim=160`, head 960 -> 4, projection 84 -> 32 -> 4. Stage A (`staged_id_stage=nid`, config `staged_nid_d80_ffn160_a_nid.json`) trains road from scratch with week as an explicit frozen zero; stage B (`tid`, `staged_nid_d80_ffn160_b_tid.json`) strictly loads the same-frequency stage-A `best_checkpoint.pt` (the best five-seed mean validation inflow MAE), freezes road (not in the optimizer), trains week from zero and the shared layers, and restarts AdamW, warmup, cosine, and the epoch counter. A and B have identical state_dict keys and shapes. Before B's first update an A-vs-B eval-mode equality check runs on a fixed real validation batch; every epoch and both published checkpoints check that B's road equals the parent table elementwise (`max_abs_delta=0`, equal hashes). The parent is passed with `--staged-parent-checkpoint/--staged-parent-sha256/--staged-parent-run-dir/--staged-parent-run-id`; B resumes only from its own `last_checkpoint.pt`. `strict=False` is never used. Lookups are counted per axis (road: N per window x 12 history steps; week: 2016 rows, 12 history + 1 target per window) under `monitoring/identity/{road,week}/`, with gradient/update records that distinguish "not enabled", "frozen", and "not hit". The queue `run_staged_nid_tid.py` (ops/audit name `mstt_staged_nid_tid_d80_ffn160`) holds 4 A jobs and 4 B jobs that wait for their parent, at most 4 concurrent trainings, one physical GPU each, with UUID/compute-PID checks under a per-card lock and a recheck before dispatch; it yields to older queues by priority, never preempts foreign processes, polls every 20 s, honors the `STOP` file, and runs the audit stages (`road`, `week` on CPU; `road_replace`, `frozen` on a free GPU) as `analysis.mstt_staged_nid_tid_d80_ffn160.run_task` once their inputs finish. `report.py` writes the Chinese `REPORT.md` and the paired CSVs into the audit directory; checkpoints, tables, candidate libraries, and ledgers stay on the data disk.
`value_only` drops only the gated value and leaves the road, TOD, and DOW
embeddings intact; it requires concat. `full` leaves that concatenation
undropped, appends the adaptive embedding, and applies the same dropout once
to the joined tensor before temporal attention. Attention and residual
dropout stay on their own outputs. A saved config or checkpoint that
omits the field is `base`, and the weight keys do not change. Conservation still
corrects the four outputs and does not treat `g` as a physical quantity.
Experiment id `state_aux_gate_d128_projected_all`. Do not resume it from a
four-channel checkpoint. `state_aux_gate_independent_mlp` keeps that gate
multiplication and replaces only the auxiliary map: separate `Linear(1,8)→SiLU→Linear(8,8)`
MLPs for speed and count, then one zero-initialized `Linear(16,32)`. It is
not the removed `state_aux_gate_split_mlp` path. `state_aux_gate_split_mlp`
configs stay rejected.

`conservation_mode` is `none`, `soft`, or `projected`. Soft and projected
are All2All or AllSpC2All losses, not extra backbone branches. Projected
loss is the four-state final error plus `projection_raw_loss_weight` times
the same error on the pre-projection output plus
`projection_consistency_weight` times the pre-projection conservation MAE.
The default error is raw-scale MAE. `mse_raw` uses squared error for those
two supervised terms and still selects the checkpoint by validation inflow
MAE. The live projected configs use raw weight 0.5 and consistency weight 0.
`projection_supervision` is `all`.

## Adding a module

Keep Embedding, Adaptive Embedding, Attention, FFN, Prediction Head, and
Conservation in their own files. A new spatial attention registers in
`SPATIAL_ATTENTION` and is selected with `spatial_attention`. Do not fold a
new traffic input into `mstt.py`; add it beside `InputEmbedding`.

## Retired experiments

Four independent TSFs, the shared-TSF MLP head, history fusion, temporal
auxiliary losses, and the other finished branches are not training paths.
Their datasets, frequencies, metrics, and run ids are in `TRAINING_RESULTS.md`.
The road-width-4 full-context independent TSF stopped on 2026-11-16 at epochs
63, 40, 38, and 28 with no test metrics and no queued continuation. That stop
is its final record.

## Data and outputs

- Train windows: `training_data_3s/datasets/fixed_uniform/sampling_seeds/seed_42/flow/window_data/{rate}/{split}/{date}/{state}.npz`.
  Pass `--dataset-id` to read another dataset under `training_data_3s/datasets/<dataset_id>/`.
  `p10_p20` is that dataset's observation key, not a numeric penetration.
- Validation and test: the same layout for seeds 42, 43, 44, 45, and 46.
  The fixed scaler, split manifest, and node order live in `training_data_3s/shared/`
  and are linked from each fixed seed. A variable dataset keeps its own input scaler.
- Graph: `training_data_3s/graph/r_graph.npz`. `adjacency[u, v] = 1` means
  traffic moves from road `u` to road `v`.
- Results:
  `training_results_3s/datasets/<dataset_id>/physical_<version>/MSTT/in_<input>__out_<target>/<observation_key>/<experiment_id>/seed_<model_seed>/<run_id>/`.
  `seed_<model_seed>` is the initialization seed. `--experiment-id` defaults to
  `baseline`; a projected run with that default is stored as
  `conservation_projected`. Pass another id to keep a separate directory.
  The config records
  `train_sampling_seed=42`, `evaluation_sampling_seeds=[42,43,44,45,46]`, and
  `physical_definition_version`. A new run gets its own `run_id` and does not
  overwrite an existing one. Historical 3s runs that did not record a physical
  version are under `legacy_unknown`.

## Protocol

The default training sampling seed is 42 (5540 windows at every rate).
`--train-sampling-seed` may select another published seed in 42–46; MSTT
passes that allowed set into `configure_sampling`, and the training window
directory must be that seed. Baseline entry points accept the same published
seeds and still default to 42. Each epoch
scores validation seeds 42–46 separately on raw-scale MAE and selects
`best_checkpoint.pt` by the unweighted mean. Test is scored the same way
after that checkpoint is restored, with per-seed metrics, the mean, and the
sample standard deviation (`ddof=1`). Test never selects the checkpoint.
All2All and AllSpC2All select by the five-seed mean validation inflow MAE.
`monitor_enabled` is the monitoring switch. False leaves the historical logs.
True collects the former levels 1–4 together under `<run_dir>/monitoring/`,
including a per-step clip ledger in `steps.jsonl`. A legacy `monitor_level`
of 0 stays off and 1–4 turns the switch on; the resolved collection level is
then 4, while `monitor_legacy_level` keeps the number that was requested.
Those records are not model weights and do not select the checkpoint.
`clip_grad_norm` 0 leaves gradients unchanged and only reads their L2 norm.
While monitoring is on, every trained epoch also writes measured gradients and
AdamW displacements to `monitoring/update_samples.csv` (per-module rows are in
`update_modules.csv` and `update_samples.jsonl`) and moment-lag rows to
`monitoring/moment_lags.csv`. Batches are taken every
`monitor_update_sample_interval` steps starting at batch 1, always including
the last three batches and, in epoch 1, the first 32. Each epoch also anchors
batch 1 and the batch at `1+floor(0.75*(N-1))`. This records the run's own
gradient processing; it does not add a clip threshold or a second switch.
Monitoring off does not allocate those buffers or write those files.
`steps.jsonl` remains the lightweight ledger of every batch.

`input_normalization_mode` defaults to `zscore` and keeps the stored NPZ
input. `mixed_sqrt_log_zscore` is an MSTT-only rebuild of the six `all_sp_c`
channels from `x_raw`: square-root Z-score for the four states, the published
Z-score for `average_speed_raw`, and log1p Z-score for
`speed_observation_count`. Parameters come from one frequency block of the
seed-42 audit file. The mode does not refit them, does not change `x_raw` or
the target scaler, and does not enter the baseline loaders. Train, the five
evaluation seeds, checkpoint resume, and level-4 probes call that same
transform. The run directory records it in `input_normalization.json`.
`fixed_divisor` replaces the model input with `x_raw / input_scale_divisors`
in `ALL_SP_C_CHANNELS` order. The divisors are an identity, not a fitted file.
Targets, `x_raw`, and the projection scaler stay unchanged.

Every new training run keeps two winners from the same validation pass.
`best_checkpoint.pt` is the lowest validation inflow MAE when the task predicts
inflow. `best_by_loss_checkpoint.pt` is the lowest validation training
objective (`val_objective_loss`). `val_loss` remains the final-prediction
criterion. A finished run writes `checkpoint_comparison.json` and then removes
`last_checkpoint.pt`. Older completed runs stay on the previous file set.

## Rules

- `MSTT/model/` must not read files or know task names. Pass the graph in.
- Default loss for the frozen backbone is raw-scale MAE. Do not change another
  model's loss to match MSTT.
- Smoke runs (`--max-train-batches` / `--max-eval-batches`) keep the `_smoke` segment that `train.py` appends. For a projected run that segment sits under `MSTT/v0.2_concat_A2A_projected/_smoke/datasets/...`. The canonical builder would otherwise drop it and write the smoke into the official experiment directory.
- Nothing under `CODE_ROOT`.

`use_class_time_embedding` enables the temporal-mix E Stage 2 layout
Value32/NID16/TOD8/JointHour8/ST24/PE8 at width 96. The single-frequency
class package is a versioned input under `training_data_3s/shared/road_classes/`.
A canonical run carries a verified copy and checks its external mapping before
restoring weights. See the Stage 2 operations README for the twenty-job matrix,
the local queue, and the separate CPU2 archive.
