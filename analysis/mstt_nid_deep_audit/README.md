# MSTT NID 道路身份嵌入审计

只读已有 checkpoint，在 CPU 上检查 16 维 node embedding 的有效秩、它能解码的道路统计和类别，以及它和 Adaptive 道路主效应的重叠。不训练，不改模型，不改 checkpoint。

```text
CUDA_VISIBLE_DEVICES= python3 -m analysis.mstt_nid_deep_audit.run_audit --stage static
CUDA_VISIBLE_DEVICES= python3 -m analysis.mstt_nid_deep_audit.run_audit --stage report
```

主对象是 5%–15% 的 `state_aux_gate_adaptive32_projected_all_monitor`。容量组、5%–35% 和已完成的道路专家运行只做静态对照。冻结干预单独成阶段，未执行时报告里会写明。

大的逐样本缓存写在数据盘 `training_results_3s/audits/mstt_nid_deep_audit/`，不进 git。
