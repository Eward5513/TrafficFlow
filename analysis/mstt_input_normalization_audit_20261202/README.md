# MSTT 输入归一化审计

这个目录只读审计 5%–15% 波动渗透率下 MSTT 六个输入通道的分布，并比较原始值、现有 Z-score、Min-Max、Log1p+Z-score、平方根+Z-score、Robust Scaling 和 Log1p+Min-Max。

不训练模型，不修改 NPZ、normalization JSON、模型或调度器。统计在 CPU 上完成。

```bash
python3 analysis/mstt_input_normalization_audit_20261202/audit_input_normalization.py --workers 32 --analyze-workers 8 --chunk-windows 64 --sample-seed 42
```

`--workers` 的默认值是 8，避免抢正在训练的任务。本次正式审计会在 `audit_config.json` 里写下实际使用的并行度。拟合种子默认 42，分析种子默认 42 和 43。四个频率分别拟合。验证集和测试集不使用。

结果解释见 `NORMALIZATION_AUDIT_REPORT.md`，字段见 `data_dictionary.md`。
