# MSTT staged NID → TID audit (d_model 80, FFN 160)

Offline analysis of the eight runs launched by `MSTT/run_staged_nid_tid.py` (ops name `mstt_staged_nid_tid_d80_ffn160`):
stage A trains the road table (NID16) with TID zero; stage B inherits A's `best_checkpoint.pt`, freezes road, and trains the
week table (TID16) from zero. Four frequencies (`30min`, `1h`, `2h`, `day`), `AllSpC2All`, `p5_p15`, model seed 42,
validation and test sampling seeds 42–46.

Large artifacts (tables, candidate libraries, replay ledgers, markers) live under
`DATA_ROOT/xuancheng26/training_results_3s/audits/mstt_staged_nid_tid_d80_ffn160/`. This directory keeps code, CSV tables,
chain manifests, and `REPORT.md` only.

## Stages (`run_task.py --stage ...`)

| Stage | Device | Input | What it does |
| --- | --- | --- | --- |
| `road` | CPU | A | PCA / effective rank of the road table; multi-K K-means (raw 16-d primary, PCA95 subspace secondary); ARI against the independent road table joined by `edge_id`; CKA and distance correlation; checks B's road equals A's. |
| `road_replace` | GPU | A, `road` | Frozen road replacement: zero, shuffle, K-means representatives for K in {1..32}, centroid and random-group controls. Test scores only the original, the pre-fixed geometric K, and the validation-selected tolerance Ks. |
| `week` | CPU | B | `week[7,288,16]` structure against the independent week table (adjacent-slot distance vs shuffle, boundary continuity, intraday spectrum, TOD/DOW ANOVA); static screen of Fourier / B-spline / low-rank calendar / K-means / controls with honest storage budgets; `replay_plan.json`. |
| `frozen` | GPU | B, `week` | One-table-at-a-time TID/NID zero and shuffle, paired Δ inflow MAE and signed bias by hour, train-flow decile, last-slice observation; TID candidate replay (NID untouched); `locked_scheme.json` from validation only, then test for the original and locked picks. |

GPU stages open the checkpoint with strict loading, freeze every parameter, replace tables only through
`embedding.override_identity(table, which)`, and verify parameter and checkpoint hashes afterwards. The original model must
reproduce the stored validation inflow MAE within 1e-3 on all five seeds before anything else is reported.

A finished stage writes `markers/<stage>_<frequency>.done.json` (`status: complete`); a rerun with the same checkpoint hash
returns immediately.

## Report

```bash
python -m analysis.mstt_staged_nid_tid_d80_ffn160.report \
  --ops /data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_staged_nid_tid_d80_ffn160 \
  --audit-data /data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/audits/mstt_staged_nid_tid_d80_ffn160
```

writes `REPORT.md` (Chinese), `paired_metrics.csv`, `paired_deltas.csv`, `frozen_inheritance_evidence.{csv,json}`,
`road_*`, `week_*`, `tid_*`, `frozen_intervention_*`, `compression_budget_comparison.csv`, and one `chain_manifest_<freq>.json`
per frequency plus `manifest.json`. Anything not finished is NA with its reason. Independent road/week references come from
the FFN96 queue (`mstt_id_pretrain_ffn96`); FFN64 references (`mstt_id_pretrain`) are listed separately and never mixed in.

Differences A − independent road and B − independent week mix width (d_model 80 / FFN 160 vs 48 / 96) with the identity
effect; B − A mixes the new week parameters with 100 extra epochs of shared-layer training. The frozen replay compares one
checkpoint with itself and is the direct evidence of table use.
