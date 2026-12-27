# R-only STAEformer

PyTorch port of [STAEformer](https://github.com/XDZhelheim/STAEformer)
(Liu et al., CIKM 2023) for the TrafficFlow R-only reconstruction task:

12 five-minute observed slots → full states at the last observed slot.
For `all_sp_c → all`, six observed channels precede TOD and DOW in the
eight-wide projection input. The output has four states. Keep the published
Xuancheng batch size from `xuancheng26_model_config("staeformer")`.
The earliest minimum of the five per-sampling validation MAEs averaged
over all states selects the checkpoint.

For one controller-managed run, lock its canonical `TRAFFICFLOW_RESULT_REL`
and pass `--defer-publication`. The worker writes a private mirror of that
leaf. After GPU exit the controller calls `task_runtime.publish_result`
with `mirror_task_id(official_leaf)` and the locked relative path.
To resume training, use the same arguments and the mirror's
`--resume .../last_checkpoint.pt`. The checkpoint stores the history,
patience, optimizer, scheduler and random states including loader shuffle.
Retry publication directly for completed runs.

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
