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
  The same prefix may also be the input root; the input and result subtrees
  stay distinct.
- `TRAFFICFLOW_TMP_ROOT` — local task directories, set in each machine's
  `~/.bashrc`: `trafficflow/tasks/<task-id>/` and scheduler control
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
or training logs into the git tree. Final audit deliverables are committed in
the checkout, as specified under audit results below. SUMO `sumocfg` paths stay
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
  `training_results_3s/datasets/<dataset_id>/physical_<version>/<model>/in_<input>__out_<target>/<observation_key>/<experiment_id>/seed_<model_seed>/<run_id>/`.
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
`~/.bashrc`.

Before task work, enter the Git worktree for that task and confirm the current
branch. Then set the code root from that worktree, including when the variable
is already present:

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
machine's `~/.bashrc`: `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`,
`GIT_COMMITTER_NAME`, and `GIT_COMMITTER_EMAIL`. Check that identity before
committing. Do not change Git configuration to set an author or committer.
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
- Final audit deliverables still go in the executing Git checkout, under the
  established audit directory, and are committed separately from code, with
  the existing large-file splitting rules. Keep bulk audit scratch data and
  oversized unsplit originals on CPU2-backed storage, not in local scratch or
  the Git tree. Check available checkout space before authorized final
  delivery. Report a blocker rather than silently omitting required results.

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
  and retry the copy when authorized. Do not repeat the training run to recover
  a failed copy.
- CPU2 is the central archive for original training results. GitHub is not.
  This rule covers the original training outputs. It does not require copying
  unchanged shared input datasets again for every run. On GPU4, bulk scratch
  follows the GPU4 storage policy. If publication already places the canonical
  result on CPU2 through the mount, verify it and do not make a second copy.
  The relative output path and the completion check stay the same.

### Audit results in the Git checkout

- Read the required training artifacts from their canonical location or the
  CPU2 archive. If a local working copy is necessary, use the configured
  temporary or data root, not the Git checkout. On GPU4, that working copy and
  other bulk audit scratch use the mounted CPU2 temporary area, not GPU4's
  local disk. Final deliverables still go into the Git checkout.
- Write final audit deliverables in the executing machine's actual Git checkout,
  following that audit's existing directory structure. That is normally
  `analysis/<audit_name>/` and its established report, table, and artifact
  subpaths. Keep existing names and locations. Do not invent a parallel results
  layout.
- Commit the actual audit deliverables required for review and reproducibility,
  including the report, tables, manifests, QC records, and necessary detailed
  audit arrays or other result files. Do not substitute a summary for required
  detailed results. Training checkpoints and training input datasets remain
  outside the repository. Temporary scratch data may remain outside the Git
  tree.
- Before committing audit results, check the size of each file to be committed.
  Split any file that cannot meet GitHub's single-file limit into parts
  strictly smaller than 100 MB. Prefer a conservative maximum part size of
  90,000,000 bytes (90 MB decimal). Use the audit's existing shard format where
  possible. Otherwise use lossless numbered parts with a small manifest or
  README recording the original filename, part order, original size, SHA-256,
  and reconstruction instructions. Verify that the parts are complete and
  reconstructable as part of authorized artifact delivery. Do not stage the
  oversized unsplit original. Preserve that original outside Git if needed. Do
  not silently omit required data, downsample it, or replace it with a pointer
  or a Git LFS object unless the user explicitly authorizes that alternative.
- Check that the new local commits the user is expected to push do not
  introduce oversized blobs. Splitting a file in a later commit does not remove
  an oversized blob from an earlier commit. If an existing commit already
  contains such a blob, report it. Do not rewrite history without approval.

### Separate code commits from audit results

- Code, configs, and documentation changes belong in a dedicated implementation
  commit. Actual generated audit results belong in a separate artifact commit.
  Do not mix implementation changes and generated audit deliverables in one
  commit, even when one task includes both implementation and execution.
- For an explicitly authorized implementation-plus-execution task, commit the
  implementation first, then execute the task, then commit the actual generated
  audit artifacts separately. Fixes to the implementation during execution stay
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
and report the actual result. Completion and artifact integrity checks required
to publish or archive an explicitly authorized run are part of that run. They
are not permission to launch another training or audit. Do not report an
end-to-end run as verified unless it actually ran and its completion evidence
was checked.
