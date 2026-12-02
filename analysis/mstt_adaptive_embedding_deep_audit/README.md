# Adaptive embedding audit

Frozen-checkpoint audit of MSTT's `[12, 1406, 64]` adaptive table.

```text
python3 analysis/mstt_adaptive_embedding_deep_audit/audit.py
python3 analysis/mstt_adaptive_embedding_deep_audit/run_audit.py --period 30min --device cuda:4 --split test --suite core --resume
python3 analysis/mstt_adaptive_embedding_deep_audit/run_audit.py --period 30min --device cuda:4 --split validation --gradients-only
python3 analysis/mstt_adaptive_embedding_deep_audit/run_audit.py --report-only
```

Completed intervention lines stay in the data-disk JSONL. A rerun skips those names and does not truncate the file. Road masks select axis -2 of `[B, 1, N, 4]`.
