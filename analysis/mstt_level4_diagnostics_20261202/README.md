# MSTT level-4 monitoring extraction (2026-12-02)

Offline read of the finished runs

`state_aux_gate_d128_projected_all_train_sampling43_monitor`

for `variable_{30min,1h,2h,day}_p5_p15`. The extractor reads

`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/`

and does not train, rewrite checkpoints, or edit monitoring logs.

Start with `EXTRACTION_REPORT.md`. It is Chinese and only states numbers that are in the tables. `architecture_and_tensor_flow.md` is the forward path of git revision `5082b980`, which wrote the logs. `monitoring_limitations.md` lists tensors the logs do not contain. `data_dictionary.md` defines each column.

| File | What one row is |
| --- | --- |
| `run_identity.json` | Verified config, best `epoch_index`, code revision |
| `coverage_audit.csv` | File presence, bytes, parsed coverage |
| `qc_checks.csv` | 220 checks; all passed for this extraction |
| `tensor_flow_schema.csv` | One stage; `not_recorded` means no numbers exist |
| `input_scale_audit.csv` | Raw and standardized inputs, plus both scalers |
| `gradient_health.csv` | Per-epoch pre-clip global norm and learning rate |
| `parameter_dynamics.csv` | First training step of a monitored epoch; sampled elements |
| `module_dynamics.csv` | Logged rollups and medians derived from the parameter rows |
| `channel_variance_summary.csv` | One saved variance or per-row gradient vector |
| `channel_variance_values.csv` | Each index of those vectors |
| `activation_and_gate_diagnostics.csv` | Hook summaries, gate probes, SwiGLU derivatives |
| `attention_diagnostics.csv` | One head on one fixed probe |
| `task_gradient_cosines.csv` | One parameter and one training probe |
| `conservation_projection_diagnostics.csv` | Probe residuals and official metric scalars |
| `full_prediction_associations.csv` | Official error buckets; no gate values |
| `probe_replay_associations.csv` | Four-window replay; gate columns belong only here |
| `evidence_index.csv` | Pointers for the report |
| `headline_numbers.json` | Compact copy of identity and per-probe gate rows |
| `checksums.csv` | sha256 of the other files in this directory |

Regenerate with:

```text
python3 analysis/mstt_level4_diagnostics_20261202/extract_level4.py
```

The script needs the data disk and CPU only. `epoch_index` is zero-based and matches `best_epoch` in the checkpoint. Training windows are sampling seed 43. The input scaler was fit on sampling seed 42; those rows are `split=scaler_fit_train` and are not the training distribution.
