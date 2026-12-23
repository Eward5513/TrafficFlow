# TrafficFlow repository instructions

## Scope and purpose

These instructions apply to the whole repository, including every machine,
experiment branch, training job, and audit job. More specific `AGENTS.md`
files may extend them for their own directory trees. They must not silently
override the execution and artifact rules below. An explicit user instruction
for the current task overrides these defaults only inside the scope that
instruction authorizes. Read this file, the applicable directory-level
`AGENTS.md`, and the task README before doing any work.

TrafficFlow is a research/data-analysis pipeline rather than an application or
service. It reconstructs vehicle trajectories from OCR data, maps OSM road IDs
to a SUMO network, runs traffic simulations at different observation
penetrations, and evaluates intersection-flow estimators.

The main data flow is:

```text
ocr -> analysis/road_network + analysis/matching
    -> analysis/simulation -> analysis/flow
                        \-> analysis/graph
 \-> reimplementation/stgcn
 \-> reimplementation/dcrnn
 \-> reimplementation/graph_wavenet
 \-> reimplementation/stsgcn
 \-> reimplementation/stfgnn
 \-> reimplementation/pdformer
 \-> reimplementation/stid
 \-> reimplementation/staeformer
 \-> reimplementation/s2s_gcn_lstm
 \-> reimplementation/tlast
 \-> reimplementation/asttn
 \-> reimplementation/stjgcn
 \-> MSTT (new backbone, not a baseline port; see MSTT/AGENTS.md)
 ```

Read `README.md` for the conceptual workflow, but treat the current scripts and
their constants as authoritative when documentation and code disagree.

Keep the git checkout and the data disks separate. `data_root.py` reads four
absolute directories from the environment when a path is used. They are not
filled in at import. All four variables remain required.

- `TRAFFICFLOW_CODE_ROOT` — the Git worktree for the current task. It must be
  the directory that contains `data_root.py` and the code that will run.
  Machines no longer pin it in `~/.bashrc`. Set it from that worktree before
  the task starts. The procedure is under Machine environment and paths.
- `TRAFFICFLOW_DATA_ROOT` — input root, set in each machine's `~/.bashrc`.
  Windows, scalers, graphs, and manifests live under
  `xuancheng26/training_data_3s/`.
- `TRAFFICFLOW_OUTPUT_ROOT` — official results, set in each machine's
  `~/.bashrc`. Published runs live under `xuancheng26/training_results_3s/`.
  The same prefix may also be the input root. The input and result subtrees
  stay distinct.
- `TRAFFICFLOW_TMP_ROOT` — local task directories, set in each machine's
  `~/.bashrc`. These include `trafficflow/tasks/<task-id>/` and scheduler control
  (`trafficflow/control/`, including the shared `gpu_uuid_locks`).
  On GPU4, bulk task artifacts do not use that machine's local temporary or
  data directories. They use the mounted CPU2 location in the GPU4 storage
  policy. Existing scheduler locks stay where they are.

A training task writes its canonical result under the temp directory, and
`task_runtime.py` publishes that one result onto the output root after the
existing completion check. Publish does not delete the temp root, another
task, or the control directory. Retry a failed publish with the same run id;
do not start a second training run to copy an already finished result.

Do not copy scripts onto the data disk. Do not write checkpoints, NPZ windows,
or training logs into the git tree. Only Markdown reports and index rows enter
the checkout under the delivery rules below. SUMO `sumocfg` paths stay
relative to each config file.

## Repository-wide working rules

- Preserve existing user changes. The repository commonly contains modified
  configs, generated networks, simulation results, and experiment outputs.
- Resolve data paths through `data_root.py`. The earlier Xuancheng package
  remains at `xuancheng26/training_data/`. The 3-second-phase package is
  `xuancheng26/training_data_3s/`. Fixed penetrations live in
  `training_data_3s/datasets/fixed_uniform/sampling_seeds/`. There is no
  top-level `sampling_seeds` alias. Shared split, node order, and the shared
  target scaler stay in `training_data_3s/shared/`. The current four road
  states are `independent_fcd_v1`: events for inflow/outflow and FCD boundary
  snapshots for accumulation. Variable-penetration datasets are
  `training_data_3s/datasets/<dataset_id>/` and carry their own input scaler.
  Train on sampling seed 42. Validation and test score seeds 42–46 and select
  checkpoints by the mean raw MAE. `sampling_seed`, `schedule_seed`, and
  `model_seed` are different. Results go to
  `training_results_3s/datasets/<dataset_id>/physical_<version>/<model>/in_<input>__out_<target>/<observation_key>/<experiment_id>/training/seed_<model_seed>/<run_id>/`.
  The non-3s `xuancheng26/training_data` and `training_results` trees are gone.
  Do not recreate them. Historical runs that lack a recorded physical version
  live under `dataset_id=legacy_unknown` and `physical_legacy_unknown`.
  `reimplementation/` does not generate datasets. Never write those artifacts
  under `CODE_ROOT`, and do not overwrite an existing result directory.
- Keep ID-like values such as VINs, OSM IDs, SUMO edge IDs, junction IDs, and
  lane IDs as strings. Do not coerce them to integers.
- Preserve deterministic seeds and stable output ordering. The default seed is
  usually `42`; changing it changes the experiment and must be explicit.
- Prefer streaming or incremental parsing for large XML/CSV files. Do not load
  FCD files, SUMO state collections, or the full network into memory without a
  concrete reason.
- Keep text, JSON, and XML output UTF-8. Preserve existing field names and XML
  structures because downstream scripts consume them directly.
- Keep SUMO config paths relative to the config file. Python/JSON defaults for
  generated data use `data_root.py` (`CODE_ROOT` vs `DATA_ROOT`); do not hard-code
  extra machine paths in model code.
- Update the relevant README or `AGENTS.md` when changing pipeline stages,
  default inputs, output locations, or experiment semantics.

## Source files versus generated artifacts

Python scripts, Markdown files, hand-maintained SUMO templates, and experiment
configuration are source. Large `.rou.xml`, `.trips.xml`, FCD CSV, result XML,
plots, logs, and `state_*.xml.gz` files are usually data or generated artifacts.

- Do not reformat, regenerate, delete, or replace large artifacts unless the
  task explicitly requires it.
- Never use a generated output as the only place to implement a behavioral
  change; update the generator or source configuration.
- Before running a script, inspect whether it overwrites outputs or recreates a
  directory. Full simulations are expensive and some runners are destructive.

## Agent execution and experiment artifacts

### Machine environment and paths

Worktrees follow the research task. A machine is not bound to one fixed
worktree. `TRAFFICFLOW_CODE_ROOT` is still required, and `data_root.py` still
reads it when a path is used. It is no longer assigned by a machine
`~/.bashrc`. Treat fixed paths in older README examples as historical.

Before task work, enter the Git worktree for that task and confirm the current
branch. Then set the code root from that worktree, including when the variable
is already present.

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
```

Confirm that this directory contains `data_root.py` and is the worktree whose
code will run. Check and set the variable again even if the environment
already has a value, so a path inherited from another worktree is not reused.

`TRAFFICFLOW_DATA_ROOT`, `TRAFFICFLOW_OUTPUT_ROOT`, and `TRAFFICFLOW_TMP_ROOT`
remain in each machine's `~/.bashrc`. Use that machine's values. Keep the
existing data layout, the CPU2 archive rules, and the GPU4 storage policy.
Do not move or replace the shared GPU lock directory.

A machine may activate its Conda environment on an interactive login. Do not
assume a non-interactive shell has already activated it. When executing a
task, check the interpreter and the runtime environment that the task will
use.

Git author and committer identity comes from the four variables in that
machine's `~/.bashrc`. Verify `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`,
`GIT_COMMITTER_NAME`, and `GIT_COMMITTER_EMAIL` before committing.
Do not change Git configuration to set an author or committer.
Do not commit as Codex or Grok by default.

When a formal task starts, the controller and every child process must inherit
the `TRAFFICFLOW_CODE_ROOT` chosen for that task. After a background task has
started, another shell changing its directory, worktree, or
`TRAFFICFLOW_CODE_ROOT` must not change that running task's code root.

- Inspect the current machine's `~/.bashrc` for `TRAFFICFLOW_DATA_ROOT`,
  `TRAFFICFLOW_OUTPUT_ROOT`, `TRAFFICFLOW_TMP_ROOT`, the Python or Conda
  setup, the four Git identity variables, and other runtime configuration
  that belongs to this project. Use that machine's configured environment.
  Do not assume another machine's paths or interpreter are valid here. Do not
  expose unrelated secrets or credentials from the shell configuration.
- Respect the four roots, `data_root.py`, and the existing repository layout.
  Resolve paths through those mechanisms.
- Keep machine-specific absolute paths out of shared model and audit code.
  Confirm that the current Git checkout, branch, and configured code root match
  the assigned task. Do not switch branches or overwrite unrelated user changes
  without authorization.
- Use the training publication and completion semantics in `task_runtime.py`.
  Do not invent a second official result tree.

#### GPU4 storage and I/O policy

These rules apply only on GPU4, and only to execution the user has explicitly
authorized. They do not change the rules for any other machine, and they do
not authorize running project programs, copying datasets, changing shell
configuration, modifying schedulers, or starting jobs during
implementation-only work.

- GPU4 has limited free local disk space and approximately 1.3 TB of system
  RAM. When running a task on GPU4, do not store bulk input copies, training
  checkpoints, predictions, monitoring data, audit intermediates, temporary
  datasets, or other large task artifacts in GPU4's local temporary or data
  directories. Use CPU2 storage mounted on GPU4 instead. Small existing
  machine-local scheduler control, lock, and status files may remain local
  when required for coordination. Do not move or break the existing shared GPU
  lock mechanism.
- Inspect GPU4's `~/.bashrc` for its data, output, and temp roots, confirm the
  actual mount, and follow the repository's existing path conventions before
  planning or running an authorized task. Set `TRAFFICFLOW_CODE_ROOT` from the
  task worktree. Resolve the mounted CPU2 output and scratch locations from
  the real configuration. Do not guess mount paths, hard-code them into shared
  code, or silently fall back to GPU4's local disk. If the required mount is
  unavailable or cannot be verified, report the blocker and stop the affected
  execution.
- Place large staging and scratch artifacts in the appropriate CPU2-backed
  temporary area, separate from the canonical result directory. Publish
  training runs with the existing `task_runtime.py` completion and publication
  semantics, and keep the canonical relative output path. If the official
  published result is already on CPU2's canonical storage through the mount,
  verify that location and completeness. No second physical copy is required.
  Do not bypass publication checks or create a duplicate result tree.
- Use GPU4's available system memory to reduce repeated reads and small random
  I/O against the mounted disk. When beneficial, preload frequently reused
  datasets, arrays, lookup tables, or audit inputs, and reuse shared read-only
  caches across workers where practical. Use bounded, chunked caching or
  streaming when a full preload is inappropriate. Size the cache against
  actual available RAM and the combined memory demand of all concurrent jobs,
  not the nominal 1.3 TB capacity. Reserve memory for training, GPU host
  buffers, other users, and the operating system. Avoid redundant per-process
  copies, swapping, and OOM failures. Do not assume all memory is available,
  and do not use an unbounded tmpfs as a substitute for disk.
- Buffer high-volume, noncritical output in memory where appropriate, and
  write it to the mounted CPU2 disk in batches or sequential chunks rather
  than issuing frequent small writes. Bound the buffer size and flush
  periodically, at stage boundaries, and before reporting completion. Keep
  checkpoints, essential logs, manifests, progress records, and
  recovery-critical artifacts durable at the required cadence. Preserve the
  existing monitoring, resume, checkpoint, and completion semantics. Do not
  defer the only copy of an essential artifact until the entire task ends, and
  do not sacrifice result completeness to reduce I/O.
- Keep all audit originals and bulk scratch on verified CPU2 storage.
  Only Markdown reports and the experiment index go to the checkout.

### Default execution scope

Treat the current request as the boundary of the task. Assume the user is
offline. Codex makes technical decisions within that boundary, records the
evidence and rationale, and continues after progress updates without waiting
for a reply.

- For review only, implementation only (including a runner), or an explicit
  no-launch request, keep verification static. Read the relevant sources and
  Git metadata and use `git diff --check`. Do not start project programs,
  background jobs or data transfers. For implementation only, review the
  changes, make the requested local commit and stop. Report the branch, SHA,
  changed paths and remaining edits. State that no tests, training or
  audits ran.
- A request to run an experiment, training, audit, rerun or extraction includes
  resource waits, monitoring, repairs and corrective reruns of that task,
  applicable acceptance checks, archiving and local delivery. Proceed without
  asking again. Audit alone cannot start training. Training alone includes its
  prescribed evaluation and index entry but adds no scientific audit.
- Background and unattended execution carry the same duty to follow through.
  Hand off early only at a stopping point the user specifies, such as launch
  or queue submission. Report what is still pending and how to resume.
- Without a specific request, do not add, modify or run tests, run smoke
  checks or validation scripts, invoke `--help` or create synthetic fixtures.
  Do not install dependencies incidentally. Keep inference, evaluation,
  simulation, data generation and scheduling within the requested work.
  Never take over unrelated jobs or expand the task to new experiments or
  remote writes beyond the authorized storage operations.

### Monitor and recover authorized work

1. Before launch, verify the worktree, code and configuration revisions,
   resources, inputs and mounts. List every expected task, dependency, reuse
   source and the evidence required at each stage. Reconcile existing batch
   and run IDs with durable control records. Track the code and configuration
   actually used by each job, including jobs that predate a fix.
2. Check that the scheduler accounts for the entire list. Confirm the first
   real computation, automatic refill of free slots and each stage transition.
   If no GPU is free, verify resource contention and keep polling until work
   starts. Follow CPU jobs too. At intervals suited to the stage duration,
   compare scheduler state, job IDs, heartbeats, logs, progress, exit codes,
   outputs and receipts. Distinguish a slow step from a stall before acting.
   Queue admission, a PID, initial progress, an empty queue, scheduler exit
   and a zero exit code are each insufficient evidence of completion.
3. Preserve failure evidence and diagnose the cause. Trace affected versions,
   inputs and dependents, including completed jobs whose results are invalid.
   Protect healthy jobs and valid results. After disconnection or scheduler
   failure, reconcile persistent state, process ownership, surviving workers
   and locks before restoring control and dispatching only missing work.
4. Prefer the smallest verifiable, recoverable fix that preserves the design.
   Repair defects, adjust concurrency or scheduling without scientific impact,
   and resume transfers as needed. Never change the model design, data split,
   seeds, effective batch size, metrics, controls, thresholds or acceptance
   criteria to get through a run. Never omit failures, fabricate success or
   resample because results are poor.
5. Review all changes and their impact, then follow the commit rules below.
   Resume only with a compatible checkpoint, configuration, code and inputs.
   Otherwise restart at the earliest invalid stage. Recompute invalid work and
   its affected downstream products within scope. Preserve old evidence and
   other runs. Refresh affected generations, reports, index rows and commits.
   Monitor and repeat acceptance. Diagnose recurring failures again and try
   other feasible remedies. A retry count alone never ends recoverable work.
6. Wait out transient faults and recheck conditions before continuing. If an
   external dependency, unresolved source conflict or required design change
   prevents progress within authority, isolate that part, try safe alternatives
   and finish all independent work. Save evidence, progress, the exact resume
   point and prerequisites. Report the blocker and unfinished items explicitly.
   Routine decisions, resource availability, elapsed time and individual
   failures never justify an early handoff.

### GPU scheduling across batches

Apply these checks to every GPU entry point, including direct launches,
training, inference, evaluation and audits. Documentation or implementation
alone grants no execution permission. Before a new experiment, trace the
actual launcher, workers and recovery path. Check for fixed slots, lists
truncated to four devices, concurrency flags, visibility masks such as
`CUDA_VISIBLE_DEVICES`, phase resets, resume checks and peak assertions.
Adapt only entry points the current task allows you to change. Preserve
device grants and explicit limits on historical batches. The user's current
instructions take precedence. “At most four GPUs” applies throughout.
“Four GPUs initially” limits startup only.

#### One startup limit per batch

1. Give each independent submission on one machine a stable
   `TRAFFICFLOW_BATCH_ID`. All groups, frequencies, seeds, training and
   subsequent GPU audits submitted together share one durable record across
   controllers. Independent submissions get separate counts and start phases
   even on the same branch.
2. Start with at most **four distinct physical GPUs** per batch. Use one
   single-GPU job per card by default. Count the union of reserved, launching
   and running UUIDs. Use one dispatcher or reserve the task and UUID
   atomically against the shared phase and count. Dispatch ready work
   immediately on as many available cards as the cap allows. Start with two
   if only two are free and refill up to four before the first exit.
   CPU-only work uses no GPU slot.
3. Lift the default cap once, on the **first exit of any task in this batch
   that actually ran on a GPU**. Confirm its GPU processes have ended and
   released the card, even if fewer than four tasks started. Record the
   transition atomically for all controllers. A crash after real GPU use
   counts. Mark it failed, isolate work exposed to the fault before refill,
   then repair, review and rerun affected work. Polls, conflicts, probe errors,
   failures before GPU work starts, CPU completions and other batches'
   exits never trigger the change.
4. In that **same dispatch cycle**, rescan all authorized GPUs and fill as
   many safely obtainable idle cards as there are ready tasks. Repeat every
   cycle, including on cards outside the initial set. Concurrency may exceed
   four immediately, even if other initial jobs are still running. Respect
   dependencies, resource headroom and explicit full-run caps throughout.
   Never reserve a card without ready work. With twelve ready jobs, eight
   idle cards and no other limit, start four. If three jobs remain running
   at the first exit and three cards are now free and lockable, start three
   more that cycle. Six run and five wait.
5. Persist batch and task identities, reservations, actual starts, phase and
   the first qualifying exit. Keep the cap lifted through final delivery,
   including group and stage changes, empty queues, audits, retries and
   disconnects. On restart, reconcile records with live workers, process
   start times, locks and exit evidence before dispatch. Recover any missed
   transition, track surviving workers and dispatch only missing work.
   Never duplicate a task or restart the startup phase on recovery.

#### Physical GPU locks

- Before launch, verify all worktrees, branches, batches and controllers
  on the host use `task_runtime.gpu_lock_dir()` outside the checkout.
  Training and GPU audits must contend on the same file even under different
  logical indices. Resolve the full physical UUID and check the real directory,
  mount and existing lock files across entry points. Confirm the same device
  number and inode for each card's file and mutual lock visibility at
  `<TRAFFICFLOW_TMP_ROOT>/trafficflow/control/gpu_uuid_locks/<full-physical-GPU-UUID>.lock`.
  Never partition locks by branch, batch, working directory or logical index.
  Batch, task and slot locks cannot replace the UUID lock. Never serialize
  independent batches behind a machine-wide compute lock.
- Probe only to find candidates. For each candidate acquire
  `fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)` before loading a model or
  allocating GPU memory. Under lock recheck physical identity, authorization,
  idleness, external processes, batch capacity and task readiness. Bind the
  worker to that UUID and verify its actual device mapping.
- On contention or a busy recheck, release this attempt's temporary resources
  and reservations safely. Keep the task queued without failure or retry
  charge. Try the remaining cards. If none are available, keep every scheduler
  running and poll with short backoff and jitter. Hold no lock that impedes
  other dispatch while waiting. Diagnose and fix permission, lock directory,
  probe and actual launch errors separately. Never bypass a lock or mask a
  fault as lack of capacity.
- Protect every GPU process until the last exits, even if the controller
  dies. Pass the locked descriptor through wrappers to workers or provide
  equivalent lifetime protection. With `pass_fds`, close the parent's copy
  after handoff without `LOCK_UN` on the shared open file description.
  On launch failure confirm no GPU process survives before releasing.
  Release promptly on last exit, before CPU aggregation or archiving.
  Never delete or recreate lock files, clear others' locks or stop their jobs.

Monitor queueing, dispatch, actual GPU use, the first exit, subsequent
concurrency and delivery. Record timestamps, batch and task IDs, phase
changes, process identities, UUIDs, resolved lock paths and contention waits.
If no contention occurred, say so. Claim observed cross-queue exclusion only
when the evidence demonstrates it.

### Training results on CPU2

- The executing machine keeps its complete official training result directory
  under its configured `TRAFFICFLOW_OUTPUT_ROOT`. Keep training artifacts
  outside the Git checkout.
- After each authorized training run completes and its canonical result is
  published, copy the complete original published result directory to CPU2 for
  long-term retention. Do not reduce the backup to metrics, selected
  checkpoints, or a summary report. Preserve every file in the published
  result, including all available checkpoints, predictions, histories, resolved
  configurations, logs, monitoring files, manifests, and other
  experiment-specific artifacts. Preserve associated official run-level
  metadata needed to interpret the run in its existing relative location as
  well. Do not recreate deleted transient files that are not part of the
  canonical published result.
- Preserve the same relative path below the official output root on both
  machines, including dataset, physical version, model, input and output
  types, observation key, experiment ID, seed, and run ID. The absolute roots
  may differ. If the source is
  `<LOCAL_OUTPUT_ROOT>/xuancheng26/training_results_3s/datasets/.../<run_id>/`,
  the backup is
  `<CPU2_OUTPUT_ROOT>/xuancheng26/training_results_3s/datasets/.../<run_id>/`.
  Do not flatten, rename, or reorganize the result tree during copying.
- Resolve CPU2's actual output root from its known environment and the existing
  SSH or NFS mount configuration. Do not guess a destination, copy into an
  unmounted directory, or hard-code an unverified machine-specific path. If the
  result is already on CPU2's canonical storage, verify its location and do not
  create a redundant copy of the same directory.
- Use a resumable copy method where appropriate. Preserve the source. Do not
  use destructive synchronization or overwrite an unrelated existing run, and
  check that the intended destination contains the complete source result. Use
  the existing completion and integrity checks and file comparisons as
  appropriate. Report any collision or missing artifact. Do not mark the backup
  complete merely because the copy command was started.
- Record training completion and CPU2 backup completion separately. On
  failure, preserve the source and transfer state and record the error and
  paths. Suspend affected writes if the mount is missing or uncertain. Once
  its identity and safety are verified, resume and verify the same backup
  under the original authorization. Never retrain to repair a copy.
- CPU2 is the central archive for original training results. GitHub is not.
  This rule covers the original training outputs. It does not require copying
  unchanged shared input datasets again for every run. On GPU4, bulk scratch
  follows the GPU4 storage policy. If publication already places the canonical
  result on CPU2 through the mount, verify it and do not make a second copy.
  The relative output path and the completion check stay the same.

### Experiment delivery and recovery

- Follow [the delivery guide](analysis/EXPERIMENT_DELIVERY.md). Preserve
  dataset, physical version, model, task, observation key and experiment.
  Within that directory use `training/seed_<model_seed>/<run_id>/` for new
  runs and `audit/<name>/<batch_id>/<generation_id>/` for single-experiment
  audits. Resume locked legacy paths in place. Archive each complete training
  run immediately on publication, without waiting for an audit. Archive each
  audit generation on completion, shared comparisons once per generation.
- Keep original evidence (including arrays, tables, figures, logs, manifests
  and QC) outside Git from creation. Verify every relative path, byte count
  and SHA-256 on CPU2. Keep manifests and receipts. Confirm the official copy
  and verification before any cleanup. Track scientific QC, publication,
  archive verification, reports, indexing and commits separately. Recover a
  failed delivery stage from verified evidence without repeating valid science.
- Update `analysis/EXPERIMENT_INDEX.md` in the executing worktree at every
  stage, including reuse, failure, partial completion and no-commit cases.
  Point to the final valid runs and generations while preserving prior batches,
  generations, manual edits and `analysis/AUDIT_REPORTS.md`.
- A future explicit request naming the experiment, batch and scope may
  authorize a one-time isolated audit data delivery under the guide. Use a
  separate data commit. Never include training originals or credentials.
  This exception is off by default and does not grant push permission.

### Separate code commits from audit results

- Unless the current user instruction forbids commits, commit implementation,
  required configuration and documentation before launching a combined task.
  Make separate implementation commits for fixes during execution.
- Deliver reviewed Markdown audit reports and only this batch's index rows in
  separate local delivery commits. Training alone still needs its index rows.
  A script's `commit=False` controls automation only. Check existing commits,
  reuse correct ones, supply missing local commits and correct superseded
  results in new commits. Honor an explicit no-commit instruction throughout,
  including in launchers, while still updating the index. Never invent a
  report or create an empty commit.
- Stage only the specified paths and changes. Preserve unrelated edits.
  Before each commit check the staged contents and total staged file bytes.
  Limit each commit to 2 GB (2,000,000,000 bytes). Split larger changes along
  logical boundaries and verify each part. Do not merge, reset, amend or
  rewrite history without explicit authorization. Never automatically push,
  force-push, create fallback branches or retry an old pending push. The user
  handles pushes by default.

### Completion and handoff

Before reporting success, reconcile the original checklist with actual
artifacts and QC. Require all applicable conditions together.

- Every requested job and downstream stage has finished and passed its
  checks or has verified reusable results. Nothing is missing, queued,
  running, partially failed or awaiting a rerun.
- CPU2 verification covers all applicable training and audit originals.
  Reports and the executing worktree's index match the final valid batch,
  runs, generations and code versions.
- Verify the SHAs, paths and contents of all required implementation and
  delivery commits against the final worktree. Account for every outstanding
  edit and any explicit no-commit instruction.

Report planned, successful, reused and unfinished counts per stage, failures,
repairs and rerun scope. Give the branch, paths and receipts for both kinds
of originals where applicable, reports, index, all commit SHAs and remaining
changes. Identify any execution or archive failure and the recovery point.
Report partial progress as such, even at a user-specified stop.

## Validation

By default use read-only source and Git review, including `git diff --check`.
Do not run project code or parse files with a validation program without
authorization. For a specific validation request do only the requested check
and report its actual result. For authorized execution, monitoring, diagnosis,
corrective reruns within the same batch and the required QC, publication and
integrity checks are part of the task. They grant no extra tests, scientific
audits or new experiments. Claim end-to-end verification only for work that
actually ran and whose completion evidence was checked.
