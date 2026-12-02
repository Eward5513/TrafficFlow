# MSTT Z-score no-clip monitoring audit (2026-12-02)

Offline read of the finished runs

`state_aux_gate_d128_projected_all_train_sampling43_zscore_no_clip_monitor`

for `variable_{30min,1h,2h,day}_p5_p15`. The extractor reads the data disk and
does not train, rewrite checkpoints, or edit monitoring logs.

Start with `EXTRACTION_REPORT.md`. Column definitions that also exist in the
level-4 audit are the same as
`analysis/mstt_level4_diagnostics_20261202/data_dictionary.md`.
`grad_norm_over_clip_fraction` is the fraction of steps that were actually
scaled. These runs set `clip_grad_norm=0`, so that fraction is 0.
`reference_over_5_fraction` counts steps whose global norm exceeded 5 and
does not mean those steps were clipped.

Regenerate with:

```text
python3 analysis/mstt_zscore_no_clip_diagnostics_20261202/run_audit.py
```

The runner starts one process per frequency. Each frequency uses
`MSTT_AUDIT_DAY_WORKERS` (default 16) while scanning input windows.
