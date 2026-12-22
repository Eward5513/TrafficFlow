# MSTT single-axis identity pretraining, round 2 (FFN96) — auto-generated tables

Machine-written summary. The reviewed narrative is in `REPORT.md`.

## Run status

| axis | freq | train | cluster | intervene | lookup reconciliation ok | params | best epoch |
|---|---|---|---|---|---|---:|---:|
| week | 30min | completed | completed | completed | True | 70392 | 64 |
| road | 30min | completed | completed | completed | True | 60632 | 73 |
| week | 1h | completed | completed | completed | True | 70392 | 65 |
| road | 1h | completed | completed | completed | True | 60632 | 73 |
| week | 2h | completed | completed | completed | True | 70392 | 80 |
| road | 2h | completed | completed | completed | True | 60632 | 73 |
| week | day | completed | completed | completed | True | 70392 | 67 |
| road | day | completed | completed | completed | True | 60632 | 90 |

## Summary

| axis | frequency | ffn_hidden_dim | best_epoch | val_inflow_mae | test_inflow_mae | entropy_effective_rank | geometric_k | geometric_silhouette | min_k_within_1pct | min_k_within_2pct | min_k_within_5pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| week | 30min | 96 | 65 | 2.7725 | 3.0462 | 9.6071 | 2 | 0.1964 | n/a | n/a | 10 |
| road | 30min | 96 | 74 | 2.3293 | 2.5754 | 7.3938 | 2 | 0.3862 | n/a | n/a | n/a |
| week | 1h | 96 | 66 | 2.7691 | 2.9342 | 9.5844 | 2 | 0.2151 | 12 | 10 | 6 |
| road | 1h | 96 | 74 | 2.3776 | 2.5957 | 7.9347 | 10 | 0.3747 | n/a | n/a | n/a |
| week | 2h | 96 | 81 | 2.9138 | 2.9125 | 9.7361 | 2 | 0.2205 | 6 | 6 | 3 |
| road | 2h | 96 | 74 | 2.3897 | 2.5185 | 8.1141 | 10 | 0.3635 | n/a | n/a | n/a |
| week | day | 96 | 68 | 2.8602 | 3.0643 | 9.5437 | 2 | 0.2075 | 6 | 6 | 2 |
| road | day | 96 | 91 | 2.3059 | 2.5567 | 8.0581 | 3 | 0.3727 | n/a | n/a | n/a |
| week | 30min | 64 | 16 | 2.7797 | 3.0662 | 6.0793 | 2 | 0.2735 | 10 | 6 | 4 |
| week | 1h | 64 | 80 | 2.8003 | 2.9806 | 10.1085 | 2 | 0.1985 | 16 | 16 | 3 |
| week | 2h | 64 | 88 | 2.9229 | 2.9269 | 11.0279 | 2 | 0.1751 | n/a | 8 | 3 |
| week | day | 64 | 72 | 2.8641 | 3.0362 | 10.8316 | 2 | 0.1869 | 24 | 6 | 4 |

## Stage status

- run_status: ok
- training_and_checkpoints: ok
- spectrum_and_evolution: ok
- cluster_and_compression: ok
- cross_frequency: ok
- time_semantics: ok
- road_semantics: ok
- ffn64_ffn96: ok
- summary: ok
- copy_clusters: ok
- figures: ok

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
