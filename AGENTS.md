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
filled in at import.

- `TRAFFICFLOW_CODE_ROOT` — this checkout. It must be the directory that
  contains `data_root.py`.
- `TRAFFICFLOW_DATA_ROOT` — input root. Windows, scalers, graphs, and manifests
  live under `xuancheng26/training_data_3s/`.
- `TRAFFICFLOW_OUTPUT_ROOT` — official results. Published runs live under
  `xuancheng26/training_results_3s/`. The same prefix may also be the input
  root; the input and result subtrees stay distinct.
- `TRAFFICFLOW_TMP_ROOT` — local task directories
  (`trafficflow/tasks/<task-id>/`) and scheduler control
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

- Inspect the current machine's `~/.bashrc` for the TrafficFlow paths, the
  Python or Conda environment, and other runtime configuration that belongs to
  this project. Use that machine's configured environment. Do not assume another
  machine's paths or interpreter are valid here. Do not expose unrelated
  secrets or credentials from the shell configuration.
- Respect `TRAFFICFLOW_CODE_ROOT`, `TRAFFICFLOW_DATA_ROOT`,
  `TRAFFICFLOW_OUTPUT_ROOT`, `TRAFFICFLOW_TMP_ROOT`, `data_root.py`, and the
  existing repository layout. Resolve paths through those mechanisms.
- In the confirmed task worktree, set
  `export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"` anew.
  Verify `data_root.py` there and pass that root unchanged to the controller
  and all children. Keep the machine's shared lock directory independent
  of the checkout and bulk scratch. Check the four Git author and committer
  variables in `~/.bashrc` before committing. Leave Git configuration intact.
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
- Inspect GPU4's `~/.bashrc`, the configured TrafficFlow roots, the actual
  mount, and the repository's existing path conventions before planning or
  running an authorized task. Resolve the mounted CPU2 output and scratch
  locations from the real configuration. Do not guess mount paths, hard-code
  them into shared code, or silently fall back to GPU4's local disk. If the
  required mount is unavailable or cannot be verified, report the blocker and
  stop the affected execution.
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

Unless the user explicitly requests otherwise for the current task:

- Read and inspect the repository, then implement the requested changes.
- Do not write new tests or modify existing tests merely to validate the task.
- Do not execute tests, smoke runs, `--help` entry points, Python validation
  scripts, synthetic fixtures, training, inference, evaluation, audits,
  simulations, data generation, schedulers, or other project programs. Do not
  launch a background job. Do not install dependencies as an incidental action.
- Read-only source inspection, ordinary Git inspection, `git diff --check`, and
  Git staging and local committing are allowed. These are not permission to
  execute project code. Do not claim that runtime validation was performed.
- Make the requested local commit and stop. Report the branch, commit SHA,
  changed files, and what was deliberately not run. Do not `git push`; the user
  pushes the commit to GitHub.
- Authorization to implement a training or audit runner is not authorization to
  start it. Authorization to execute one particular task does not authorize
  unrelated tests or other tasks.

The data-handling rules below apply when training or auditing has been
explicitly authorized. They do not authorize starting training, an audit, or a
data transfer during implementation-only work.

### Monitor and recover authorized work

Assume the user is offline. For authorized execution, follow the entire
submission through acceptance, including resource waits and background
work, unless the user sets an earlier stop. Audit-only work reuses verified
training. Training alone adds no scientific audit.

- Verify the worktree, versions, inputs, mounts and capacity. Track every
  requested job, dependency, reuse source and expected result. Check actual
  progress against heartbeats, logs, process identities, exits and receipts.
  Follow CPU stages too. An empty queue or zero exit code cannot establish
  completion.
- Preserve failure evidence. Diagnose and repair within scope, review fixes
  and commit them separately. Keep the research protocol unchanged. Resume
  compatible checkpoints or rerun only affected tasks and invalid downstream
  stages. Recheck each result. Investigate repeated failures and continue
  through recoverable faults without waiting for instructions. Protect valid
  results and unrelated jobs. Retry failed publication, archiving or delivery
  from the last verified step without repeating valid computation.
- Before normal handoff, verify that all requested training runs and audits
  passed their checks. Confirm complete CPU2 archives against manifests
  and receipts. Verify updated Markdown reports, index rows and required
  local commits. Account for every job, failure, repair and outstanding
  edit. If a blocker exceeds the task's authority, finish independent work
  and report the evidence, missing items and exact recovery point.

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
- Record training completion and CPU2 backup completion separately. If the
  backup fails, preserve the local result, report the actual error and paths,
  and resume that copy under the original authorization once the destination
  and mount are verified. Never retrain to recover a failed copy.
- CPU2 is the central archive for original training results. GitHub is not.
  This rule covers the original training outputs. It does not require copying
  unchanged shared input datasets again for every run. On GPU4, bulk scratch
  follows the GPU4 storage policy. If publication already places the canonical
  result on CPU2 through the mount, verify it and do not make a second copy.
  The relative output path and the completion check stay the same.

### Experiment delivery and recovery

- Use [the delivery guide](analysis/EXPERIMENT_DELIVERY.md). Keep the dataset,
  physical version, model, task, observation key and experiment unchanged.
  New runs use `training/seed_<model_seed>/<run_id>` inside the experiment.
  Keep single-experiment audits there under
  `audit/<name>/<batch_id>/<generation_id>/` and joint audits at their
  established shared location. Resume locked legacy paths in place. Archive
  each complete run on publication and each audit generation on completion
  independently on verified CPU2 storage.
- All original evidence, including arrays, tables, figures, manifests, logs
  and QC, must stay outside Git from creation. Retain all files and verify
  each manifest entry's relative path, byte count and SHA-256 against CPU2
  before cleanup. Track scientific QC, publication, CPU2 verification,
  reports, indexing and commits separately.
- Always update `analysis/EXPERIMENT_INDEX.md` in the executing checkout at
  each stage, including reuse, failure, partial and no-commit runs. Preserve
  prior batches, generations, manual edits and `analysis/AUDIT_REPORTS.md`.
  Only deliver reviewed Markdown narratives and this batch's index rows.
  Honor existing local commit permissions. Never automatically push, create
  fallback branches or retry an old pending push. Limit commits to 2 GB.
- A future explicit request naming the experiment, batch and scope may
  authorize a one-time isolated audit data delivery under the guide. Use a
  separate data commit. Never include training originals or credentials.
  This exception is off by default and does not grant push permission.

### Separate code commits from audit results

- Code, configs, and documentation changes belong in a dedicated implementation
  commit. Reports and index changes belong in a separate commit.
  Do not mix implementation changes and generated audit deliverables in one
  commit, even when one task includes both implementation and execution.
- For an explicitly authorized implementation-plus-execution task, commit the
  implementation first, then execute the task, then commit only authorized Markdown reports
  and index rows separately. Fixes to the implementation during execution stay
  in implementation commits. Do not create an empty or fabricated artifact
  commit for an audit that has not run.
- Stage only files relevant to the requested task. Preserve other modifications.
  Do not merge, reset, amend previous commits, force-push, or rewrite history
  without explicit authorization. The user handles all pushes.
- At handoff, report the current branch, the implementation commit SHA or SHAs,
  the audit artifact commit SHA or SHAs when present, remaining worktree
  changes, and any execution or backup failures. For implementation-only work,
  state that no tests, training, or audit programs were run. Do not report
  generated results or a CPU2 backup that has not actually been produced and
  checked.

## Validation

By default, validation is limited to read-only review of the source changes and
Git metadata, including `git diff --check`. Do not create or execute tests,
parse changed files by running validation programs, call `--help`, or run
project code unless that step was explicitly requested. When a particular
execution or validation step is explicitly authorized, perform only that step
and report the actual result. Authorized execution includes monitoring,
corrective reruns within scope and the completion and integrity checks for
publication and archiving. Never add unrelated training or audits. Report
end-to-end verification only after the run and its completion checks.
