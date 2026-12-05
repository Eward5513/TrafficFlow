# MSTT temporal identity continuous compression and function decomposition audit

Offline, CPU-only audit of already trained MSTT temporal identity tables. It does not train anything and never
touches a GPU (`CUDA_VISIBLE_DEVICES=""` in every process, checkpoints opened with `map_location="cpu"`).

| Group | Table | Experiment | Source runs |
| --- | --- | --- | --- |
| A | Adaptive32 D TOD8 `[288, 8]` | `state_aux_gate_adaptive32_projected_all_monitor` | four frequencies, p5_p15 |
| B | FFN64 independent week TID `[2016, 16]` | `pretrain_week16_value32_tsf48` | four frequencies, p5_p15 |
| C | FFN96 week TID `[2016, 16]` | `pretrain_week16_value32_tsf48_ffn96` | included only once the run is formally complete, closed and reconciled |

`week_slot = DOW * 288 + TOD`, DOW = 0 Monday, TOD = 0 at 00:00. Model seed 42. Evaluation sampling seeds 42-46 are
five evaluations of one trained model, not five trainings.

## Stages

1. **Static** (`static_stage.py`, no forward): raw structure and ranks, continuity against shuffled controls,
   two-way TID decomposition, Fourier/DCT/spline/Haar/PLA/PCA/joint/SSA/clustering candidates, honest storage budgets.
2. **Frozen replay** (`frozen_replay.py`): the real MSTT forward on CPU with only the TOD or TID table replaced
   (restored afterwards; parameter and checkpoint hashes verified after every pass). The Original model must reproduce
   the stored validation Inflow MAE within 1e-3 on all five seeds before any compression result is used (`ledger.gate_state`).
   Screening (48 evenly spaced windows per validation day, seed 42) selects candidates for the full five-seed validation
   replay; the test split is used only for candidates fixed from validation results beforehand.
3. **Analysis** (`analysis_stage.py`, `tables.py`, `figures.py`): CSVs, Pareto fronts, minimum-budget thresholds,
   cross-frequency / TOD-vs-TID / FFN64-vs-FFN96 comparisons, figures, `qc.json`, `REPORT.md`.

## Running

```bash
python -m analysis.mstt_temporal_identity_compression_audit.run_audit run --watch   # discover, static, replay queue; resumable
python -m analysis.mstt_temporal_identity_compression_audit.run_audit analyze       # CSVs, figures, qc.json, manifest.json
python -m analysis.mstt_temporal_identity_compression_audit.run_audit status
```

`run` starts new replay workers only while measured CPU use stays under `--cpu-fraction` of the logical cores and memory
stays above the reserve (workers are niced +10, 4 threads each, passive OpenMP waits). Every replay pass is one JSON
file keyed by `(replay version, run, checkpoint hash, original table hash, candidate table hash, split, seed, window)`;
reruns skip finished passes. `--watch` keeps polling for the FFN96 runs and adds them without blocking A and B.

## Where things live

Code, CSVs, figures and the report are in this directory. Candidate tables, coefficient libraries, per-pass replay JSON,
selection files, logs and the job state are under
`DATA_ROOT/xuancheng26/training_results_3s/audits/mstt_temporal_identity_compression_audit/`
(`static/<model>/`, `replay/<model>/`, `state/`, `logs/`). Every deployable candidate is `mu + Phi C W` rebuilt from the
float32 coefficients stored in `static/<model>/lib_*.npz` with the deterministic recipe in `candidates.json`.

## Budgets

`budget_float32_eq = storage_bytes / 4`. Coefficients, factor matrices, mean vectors and class representatives are float32;
class labels and sparse positions are bit-packed at `ceil(log2 K)` bits per row. SSA is a diagnostic with no storage scheme
and is excluded from budgets and Pareto fronts. Fixed bases (Fourier, DCT, spline knots) cost no stored parameters; adaptive
bases (PCA factors, selected frequencies, K-means centres) are charged in full.
