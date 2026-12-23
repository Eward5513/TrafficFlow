# MSTT instructions

MSTT is this project's backbone, not a port of a published model. It reuses
`reimplementation/common/` for windows, metrics, and the five-seed evaluation
protocol. Model math stays in `MSTT/model/`.

The repository-root `AGENTS.md` still governs execution, paths, training
backup, audit delivery, and commits. A task instruction overrides those
defaults only inside the scope it explicitly authorizes. This file is the
current research baseline.
[IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md) is optional and is
not the current experiment spec. When this file, that reference, and the code
disagree, follow the code and this file.

## Current research baseline

The default research parent and control is Temporal Mix E, time-decomposition
group E. The label `E` in `MSTT/run_time_decomposition.py` means this layout.
It is not a road-class expert (`configs/road_class_experts/`), not the
mixed-normalization config `..._mixed_norm_e.json`, and not an expert arm in a
later specialization audit. Match `experiment_id` before treating another "E"
result as this control.

- Parent config: `MSTT/configs/time_decomposition/tod_jointhour.json`.
- `experiment_id=state_aux_gate_tod8_jointhour8_projected_all`.
- `time_layout=tod_jointhour`. Task `AllSpC2All`. The target is last-observed-step
  reconstruction. History length 12. Node count 1406.
- This is the research parent, not the CLI default. `configs/default.json`
  remains the program default (`d_model=128`, adaptive width 64). Do not
  replace that file, and do not change model defaults, to make E the CLI default.

Unless the user asks for another model, dataset, or control, start a new
experiment from this config and change only the factor under test and the
dependencies that factor requires. Keep the rest of the structure, data
definition, normalization, optimizer, training budget, and evaluation protocol.
Give the new experiment its own config, experiment id, and run id. Do not edit
the E config or overwrite an existing E result. Compare against the real E run
on the same data, frequency, sampling seed, model seed, and metric. If that
paired result does not exist, say so. Do not treat a different condition as
the baseline, and do not start a replacement run. A later method that beats E
does not replace this baseline unless the user explicitly updates this section.

`use_tod` and `use_dow` are false, and the old TOD/DOW widths are 0. Time is
still represented by `time_layout`. E is not independent TOD8+DOW8 and not
Hour8+Daytype8. Do not describe E with historical `d_model=128`, Adaptive64,
or another FFN width. The parent config holds the full parameter set.

| Part | Temporal Mix E |
| --- | --- |
| Input | AllSpC2All: four traffic states plus speed and count |
| Value | `state_aux_gate`: four independent 1→8→8 MLPs concatenated to Value32. Speed and count share an auxiliary gate that multiplies that 32-d state. They are not extra value features. |
| NID | Independent road embedding, 16-d |
| TOD | 288×8 fine time-of-day table |
| JointHour | 48×8 hour × day-type table. Index `day_type * 24 + time_of_day // 12`. Day type is the official work/rest label (0/1), not a Monday–Friday rule. |
| Base | Value32 + NID16 + TOD8 + JointHour8 = 64. `embedding_dropout_scope=base` |
| Adaptive | `[12, 1406, 32]` relative window position × road. After concat, `d_model=96` |
| Backbone | One shared TSF, T→S→FFN. `attention_layout=factorized_ts`, `attention_order=TS`, `ffn_placement=after_spatial` |
| Attention | 4 heads × 24 (`d_model / num_heads`; `attention_head_dim` is null). QK-Norm, temporal RoPE, global spatial attention, existing RMSNorm and residual. No extra sparse or expert structure |
| FFN | SwiGLU, `ffn_hidden_dim=176` |
| Head | Flatten. Twelve history positions predict the four full states at the last observed step |
| Conservation | `projected`. Projection hidden dim 32. `projection_supervision=all`. Raw loss weight 0.5. Consistency weight 0.0 |

## Model development

Keep Embedding, Adaptive Embedding, Attention, FFN, Prediction Head, and
Conservation in their own files. `MSTT/model/` must not read task files or
know experiment names. Pass the graph in. Register a new spatial attention in
`SPATIAL_ATTENTION` (`MSTT/model/attention.py`) and select it with
`spatial_attention`. Add a new traffic input beside `InputEmbedding`, not
inside `mstt.py`.

A new experiment changes only what the question requires. Do not silently
change the optimizer, loss, width, head count, epoch budget, or split to fit
a new module. State a structural coupling explicitly. Load a usable checkpoint
with `strict=True` (`MSTT/trainer.py`). A removed structure must fail. Do not
restore a deleted module to reload an old checkpoint, and do not pass
`strict=False`. Inert leftover fields on a live checkpoint are dropped at read
time; live weights still load strictly. The field list is in the reference.

## Training and evaluation

The default research matrix is `p5_p15` at `30min`, `1h`, `2h`, and `day`,
with dataset ids `variable_<freq>_p5_p15`. That is the control condition, not
a ban on another dataset the user names. Match the physical definition, node
order, split, and input and target scalers. Do not reuse a scaler, vehicle
list, or checkpoint across frequency or penetration.

`train_sampling_seed=42` and `model_seed=42` are E's configured defaults.
They are independent of the schedule seed. Validation and test use sampling
seeds 42–46. Those five seeds are evaluation draws, not five trained models.
AllSpC2All selects `best_checkpoint.pt` by the five-seed mean raw validation
inflow MAE. `best_by_loss_checkpoint.pt` is the lowest validation training
objective from the same pass. Test is final evaluation only. It does not
select the checkpoint, K, rank, or any other hyperparameter. Report each seed,
the mean, and the sample standard deviation, as the current scorer does.

E's training settings, confirmed in the parent config and `MSTT/trainer.py`:
100 epochs, train/eval batch 16/32, AdamW, learning rate 1e-3, weight decay
1e-4, 5-epoch warmup, cosine schedule, raw MAE, gradient clip 5, dropout /
attention dropout / embedding dropout 0.1, z-score inputs, monitoring on.
The resolved config wins if a launcher overrides a field.

Keep that protocol unless the user makes the change an experimental factor.
Smoke limits (`--max-train-batches` / `--max-eval-batches`) stay in the
`_smoke` segment so they cannot land in the official experiment directory.
This does not authorize a smoke run.

## Execution and artifacts

Follow the [root execution rules](../AGENTS.md#agent-execution-and-experiment-artifacts)
and [delivery guide](../analysis/EXPERIMENT_DELIVERY.md). Confirm the task
worktree and branch, set `TRAFFICFLOW_CODE_ROOT` anew from
`git rev-parse --show-toplevel` and check `data_root.py` before using paths.
Pass this root to the controller and every child. Use the machine's
`~/.bashrc` for the data, output and temporary roots and verify all four
Git identity variables before committing. Leave Git configuration intact.

For review only, implementation only or an explicit no-launch request, keep
checks static. Tests and `--help` need a specific request. For execution,
follow each requested frequency and seed from resource waits through real
computation, evaluation, any requested audits and final acceptance. Continue
after background launch unless the user sets an earlier stop. Diagnose and
fix failures autonomously. Resume or rerun only invalid work and its affected
dependents under the same protocol. Recheck each stage. Reuse verified runs
for audit-only work and add no scientific audit to training alone.

For [SPA8](../analysis/mstt_spatial_proxy_attention_audit/README.md),
respect `STOP` and worker locks. If the supervisor exhausts its attempts,
diagnose the failure against the frozen plan and frequency receipts before
resuming compatible work. `--commit-delivery` controls automatic local
delivery. Verify the final report and index even when the flag was omitted.

At publication, archive and verify the full run at the same path relative
to CPU2's output root.
Archive and verify each audit generation as it finishes, including the common
comparison once. Update `analysis/EXPERIMENT_INDEX.md` in this worktree at
each stage, even for reuse, partial results, failures or disabled commits.
Keep implementation and fixes separate from local delivery of reviewed
Markdown reports and this batch's index rows. Supply missing commits unless
the user forbids commits. Audit originals require separate, one-time export
authorization. Never push automatically. Apply the
[root exit checks](../AGENTS.md#completion-and-handoff) before handoff.

### GPU dispatch

Follow this branch's [GPU scheduling rules](../AGENTS.md#gpu-scheduling-across-batches)
for every MSTT GPU launch. Check the actual launcher and resume limits first.
All controllers, groups, frequencies, seeds and later GPU audits in one
submission on one host share one batch ID and phase. Start ready work on
up to four physical UUIDs total, including reservations and launches. On the
first confirmed exit and release after actual GPU use in this batch, even
on failure, lift the default cap. Rescan all authorized cards that same
cycle and fill every safe slot with ready work each cycle thereafter.
Honor explicit full-run caps. Preserve the phase through retries, audits
and restarts. Reconcile live workers and locks before resuming without
duplicates.

Across batches, training and audits contend on the same nonblocking
exclusive lock per physical UUID. Recheck under lock and protect workers
through last GPU exit. If busy, keep the task queued without spending a
retry, try other cards and keep polling. Follow failures through repair,
rerun and delivery under the root rules.

Keep the original SPA8 plan's four-worker limit per stage and its CPU
budget when resuming that study. Those limits apply only to that plan.

## Where to find details

Read these only when the current task needs them. They are not required
reading and they are not the current experiment spec.

- [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md) — other layouts,
  schedulers, monitoring, and compatibility.
- [TRAINING_RESULTS.md](TRAINING_RESULTS.md) — finished runs that are no longer
  a training path. It does not currently record Temporal Mix E metrics.
- [README.md](README.md) — entry points. Its "default" is `configs/default.json`.
- Parent config `configs/time_decomposition/tod_jointhour.json`, plus
  `MSTT/time_tables.py`, `MSTT/model/embedding.py`, and `MSTT/trainer.py`.
