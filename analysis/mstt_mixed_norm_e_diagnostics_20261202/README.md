# MSTT mixed-normalization monitoring audit (2026-12-02)

Offline read of the finished runs

`state_aux_gate_d128_projected_all_train_sampling43_mixed_norm_e_monitor`

for `variable_{30min,1h,2h,day}_p5_p15`. The extractor reads the data disk and
does not train, rewrite checkpoints, or edit monitoring logs.

Start with `EXTRACTION_REPORT.md`. Column definitions that also exist in the
Z-score level-4 audit are the same as
`analysis/mstt_level4_diagnostics_20261202/data_dictionary.md`.
Rows with `representation=mixed_sqrt_log_zscore` are the model input after
the published mixed transform. Rows with `representation=standardized` are
the stored NPZ Z-score, which this experiment does not feed to the model.

Regenerate with:

```text
python3 analysis/mstt_mixed_norm_e_diagnostics_20261202/run_audit.py
```

The runner starts one process per frequency. Each frequency uses
`MSTT_AUDIT_DAY_WORKERS` (default 16) for the mixed-input day scan.
