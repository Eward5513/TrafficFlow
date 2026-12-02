# MSTT adaptive capacity and inflow heterogeneity

This directory records the 24 from-scratch runs and their audit. The 64-d
reference runs stay in their original result directories and are not retrained.

Train-only inflow statistics live on the data disk:

`training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz`

`run_audit.py --incremental` refreshes summaries from completed runs.
`run_audit.py --finalize` adds adaptive-table spectra after the checkpoints
exist. Missing test metrics stay pending.
