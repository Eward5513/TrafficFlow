# MSTT temporal dominant-channel audit

CPU-only read of eight finished checkpoints. It does not train, does not edit
checkpoints or monitoring logs, and does not use a GPU.

The eight runs are the sampling-seed-43 clip-50 Z-score models and the
fixed-divisor models `x_raw / [1, 1, 1, 1, 2, 300]`. Each audit loads
`best_checkpoint.pt`.

Large per-model caches stay on the data disk:

`training_results_3s/audits/mstt_temporal_dominant_channel_deep_audit/`

Start with `CONCLUSION.md` and `REPORT.md`.

```text
CUDA_VISIBLE_DEVICES="" MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_dominant_channel_deep_audit/worker.py <spec.json>
PYTHONPATH=. python3 analysis/mstt_temporal_dominant_channel_deep_audit/summarize.py
python3 -m unittest analysis/mstt_temporal_dominant_channel_deep_audit/test_temporal_math.py
```

This run used four worker processes at a time, four threads each. The two
waves took about 763 s and 758 s.
