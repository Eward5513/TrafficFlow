# Road-pattern and MSTT node-embedding audit

CPU-only read of the shared Xuancheng26 full-day labels and finished MSTT
checkpoints. It does not train a model, does not edit datasets, and does not
write into existing run directories.

```text
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 analysis/mstt_road_pattern_nid_audit/audit.py
```

Labels come from
`training_data_3s/shared/sequence_targets_12step/*/YYYY_MM_DD.npz`
(`full_raw`, shape `[288, 1406, 4]`). Window NPZ files cover 277 target slots
and are not used to build road statistics.

The primary checkpoints are
`state_aux_gate_d128_projected_all`, sampling/model seed 42, observation
`p5_p15`, one run per frequency. Those runs saved only `best_checkpoint.pt`
(the inflow-MAE winner). A loss-selected twin was not on disk. No completed
`p5_p35` all_sp_c MSTT run was found. `p10_p20` and the finished
sampling-seed-43 clip-50 runs are included in the embedding comparison.

Large arrays, including the 288-slot inflow profile, stay under
`training_results_3s/operations/mstt_road_pattern_nid_audit/`.
Start with `REPORT.md`.
