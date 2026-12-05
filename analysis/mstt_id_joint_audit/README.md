# MSTT NID16 + TOW16 joint identity audit

Experiment `joint_nid16_tow16_value32_tsf64_ffn176` (`MSTT/configs/id_joint/`, mode `pretrain_id_axis="road_week"`):
Value32 + NID16 + TOW16 concatenated to 64 dimensions, Adaptive off, one model seed (42), four frequencies.
`MSTT/run_id_joint.py` trains the four runs and then runs this audit on the CPU, without touching other jobs.

Stages (one process per stage and frequency, `python -m analysis.mstt_id_joint_audit.run_task --stage ...`):

| stage | work | writes (data disk, `training_results_3s/audits/mstt_id_joint/<stage>/<frequency>/`) |
| --- | --- | --- |
| `static` | table structure, probes, K-means sweep, low-rank metrics, TOW spectra/ANOVA, compression candidate libraries | static CSVs, candidate libraries, replay plans |
| `screen` | fixed-validation screening replay (seed 42, 48 windows/day): interventions, every planned candidate, residual recovery, PCA directions, spectral bands, joint pairs | screening CSVs, `finalists.json` |
| `full` | five-seed validation of the finalists and pairs; baseline must reconcile to the saved metrics within 1e-3; thresholds, Pareto, non-additivity J, locked picks; frozen NID interventions on Adaptive0 and standalone NID | validation CSVs, `locked.json` |
| `test` | unmodified checkpoint plus the validation-locked picks on the test split | test CSVs |

`report.py` collects everything into this directory (CSV tables, `figures/`, `qc.json`, `REPORT_auto.md`,
`REPORT.md`). Test never selects K, rank, frequency count or residual fraction. Unfinished stages are NA.
Ledgers make every stage resumable; checkpoints are hashed before and after each stage.
