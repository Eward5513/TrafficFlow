# R-only STAEformer

PyTorch port of [STAEformer](https://github.com/XDZhelheim/STAEformer)
(Liu et al., CIKM 2023) for the TrafficFlow R-only reconstruction task:

12 five-minute observed inflow windows → full inflow at the last observed slot.

The original model concatenates feature, periodicity, and spatio-temporal
adaptive embeddings, then runs all temporal Transformer layers before all
spatial Transformer layers. It does **not** use a road graph.

Original traffic config: `reference/STAEformer/model/STAEformer.yaml` PEMS04.

```bash
python3 reimplementation/staeformer/tests/run_and_report.py
python3 reimplementation/staeformer/train_r_only_staeformer.py --smoke-test-only
# later, official 7-rate training (do not run during this migration):
python3 reimplementation/staeformer/train_r_only_staeformer.py --config /data5/tzhang174/TrafficFlow/xuancheng26/training_data/config/staeformer/r_only_staeformer.json
```

## GPU3 direct H1 forecast

The separate module `reimplementation.staeformer.run_forecast_h1` reads one
verified CPU2 release of `forecast_h1/base_h1`. It only runs the eight
`variable_{30min,1h,2h,day}_{p5_p15,p5_p35}` cases for ASC2A, one fit each.
Use the published STAEformer configuration under `training_data_3s/config`.
The six partial traffic channels at s through s+11 plus historical TOD and
Monday-zero DOW predict the four full states at s+12. There are 276 windows
per day. Source windows and the reconstruction entry retain their original
277 rows and last-slot labels. Only the verified partial input slots are
cached locally. The forecast labels are read from the shared H1 publication.

For an authorized run, enter the baseline worktree with GPU3's configured
Conda environment and roots. Check the CPU2 NFS export against the host mount
configuration, confirm the output root is that mount, and set
`TRAFFICFLOW_CPU2_MOUNT_SOURCE` to the verified source string. Pin the batch
and version before starting. The following also resumes the same batch.

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_CPU2_OUTPUT_ROOT"
python -m reimplementation.staeformer.run_forecast_h1 --detach \
  --batch "$BATCH" --version "$VERSION"
```

Use a batch starting with `staeh1_`. Inspect
`$TRAFFICFLOW_TMP_ROOT/trafficflow/control/staeformer_forecast_h1/$BATCH/`
for `plan.json`, `controller.log`, `status.json`, `attempts/` and per-dataset
receipts. Confirm the controller and worker PIDs, their logs and the GPU
UUID locks before recovery. The GPU3 lock files must already identify the
shared inodes at `task_runtime.gpu_lock_dir()`. Each GPU process inherits
one exclusive UUID lock. CPU validation, publication and audits can proceed
while other cards train. A second failure of the same stage at the same
revision holds that job for investigation. A committed correction allows
redispatch. Reuse the same plan and run IDs after process interruption.

Only complete epochs are resumed from `last_checkpoint.pt`, including the
sampler generator, random states, optimizer, scheduler, history and both
best records. The earliest minimum five-seed raw validation inflow MAE
selects the H1 weights. Four-state mean validation MAE controls native
patience. The validation replay gate precedes testing. The selection file
records zero-based epochs and SHA-256 for both weights. A completed endpoint
is reused on publication or audit recovery. Publication retains the local
source, with the complete official copy verified in place on CPU2.
Each experimental result under `staeformer_forecast_h1_direct` has separate
`training/` and `audit/` receipts. Check `complete.json`, the combined report
under `analysis/staeformer_forecast_h1/report/<batch>/v1/` and the experiment
index before the separate local Markdown delivery commit.
