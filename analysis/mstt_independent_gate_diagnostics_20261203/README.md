# MSTT independent auxiliary-gate monitoring audit (2026-12-03)

Offline read of the finished runs

`state_aux_gate_independent_mlp_d128_projected_all`

for `variable_{30min,1h,2h,day}_p5_p15`. The extractor reads the data disk and
does not train, rewrite checkpoints, or edit monitoring logs.

Start with `EXTRACTION_REPORT.md`. Column definitions that also exist in the
level-4 audit are the same as
`analysis/mstt_level4_diagnostics_20261202/data_dictionary.md`.
These runs train on sampling seed 42 and set `clip_grad_norm=5`, so
`grad_norm_over_clip_fraction` matches `reference_over_5_fraction`.

Regenerate with:

```text
python3 analysis/mstt_independent_gate_diagnostics_20261203/run_audit.py
```

The runner starts one process per frequency. Each frequency uses
`MSTT_AUDIT_DAY_WORKERS` (default 16) while scanning input windows. It also
sets `MSTT_AUDIT_TRAIN_SEED=42` and `MSTT_AUDIT_GATE=independent`.
