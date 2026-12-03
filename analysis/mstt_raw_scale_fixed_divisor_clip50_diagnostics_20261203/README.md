# MSTT raw-scale fixed-divisor monitoring audit (2026-12-03)

Offline read of the finished runs

`state_aux_gate_raw4_speed2_count300_clip50_sampling43_monitor`

for `variable_{30min,1h,2h,day}_p5_p15`. The model input is physical `x_raw`
divided by `[1, 1, 1, 1, 2, 300]` in channel order inflow, outflow,
accumulation_start, accumulation_end, average_speed_raw,
speed_observation_count. Stored window `x` remains the dataset z-score and is
not the tensor these runs trained on. The extractor reads the data disk and
does not train, rewrite checkpoints, or edit monitoring logs.

Start with `EXTRACTION_REPORT.md`. Column definitions that also exist in the
level-4 audit are the same as
`analysis/mstt_level4_diagnostics_20261202/data_dictionary.md`.
`grad_norm_over_clip_fraction` is the fraction of steps actually scaled to
`clip_grad_norm=50`. `reference_over_5_fraction` counts steps whose global
norm exceeded 5 and does not mean those steps were clipped.

Regenerate with:

```text
MSTT_AUDIT_DAY_WORKERS=8 python3 analysis/mstt_raw_scale_fixed_divisor_clip50_diagnostics_20261203/run_audit.py
```

The runner starts one process per frequency. Each frequency uses
`MSTT_AUDIT_DAY_WORKERS` (default 16) while scanning input windows.
