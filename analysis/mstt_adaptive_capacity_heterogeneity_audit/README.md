# MSTT adaptive capacity and inflow heterogeneity

This directory records the 24 from-scratch runs and their audit. The 64-d
reference runs stay in their original result directories and are not retrained.
The adaptive widths 0, 8, and 16 (groups A, B, and C, four frequencies, p5_p15)
had their result directories removed from the data disk on 2026-12-08 after the
five-seed metrics were copied into `MSTT/TRAINING_RESULTS.md`. The tables in
this directory are the remaining audit record.

Train-only inflow statistics live on the data disk:

`training_data_3s/shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz`

`audit_completed.py` scores every scheduler job whose status is `completed`,
plus the 64-d reference. It reads saved metrics, monitoring logs, checkpoints,
and test predictions. It does not train and does not launch frozen
interventions. The published `REPORT.md` includes B (8-d) and C (16-d) once
those runs are completed; earlier excerpts left them pending while they were
still training.

`run_audit.py --incremental` writes a live status snapshot under
`incremental/`. That snapshot is not the published audit, and the scheduler
refresh does not replace `REPORT.md`.
