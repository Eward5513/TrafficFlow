# Adaptive0 NID 阶段性审计

这个目录只审计已经发布的时间混合 E / Adaptive0 预训练（`state_aux_gate_tod8_jointhour8_adaptive0_pretrain`）学到的 NID16。它不挂在训练调度器上，也不改 checkpoint。

默认频率是 `30min,1h`。产出的道路类别标记为 `two_frequency_provisional`。四频还没齐时不要把这份共识当成最终分类，也不要在四频重算时把它当作第三个模型。

重型数组写在输入根的 `xuancheng26/training_results_3s/audits/mstt_temporal_mix_e_adaptive0_nid_audit/<audit_id>/`。本目录的 `report/<audit_id>/` 只放报告、轻量 CSV/JSON、图和逐道路标签。

主表征是验证流入 MAE 选中的 `best_checkpoint.pt`（`embedding.node_embedding.weight`，形状 `(1406, 16)`）。`best_by_loss_checkpoint.pt` 只做敏感性对照。节点顺序必须能用该 run 的 `resolved_config.json` 重新通过 `load_r_graph`（`r_graph.npz`、`r_nodes.csv`、`node_mapping.csv` 三者一致），否则不发布标签。

CPU 主流程：

```bash
python -m analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run \
  --audit-id gpu2-adaptive0-nid-30min-1h \
  --frequencies 30min,1h \
  --workers 4 \
  --threads 4
```

需要指定已经发布的目录时：

```bash
python -m analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run \
  --audit-id gpu2-adaptive0-nid-30min-1h \
  --frequencies 30min,1h \
  --run 30min=/path/to/published/30min/run \
  --run 1h=/path/to/published/1h/run \
  --reference e:30min=/path/to/e/run \
  --reference nid_ffn96:30min=/path/to/nid/run
```

可选 GPU 干预（冻结前向，不改标签，最多两张空卡，每频最多 128 个验证窗口）。卡被占用时加上 `--gpu-wait` 才会轮询；审计控制目录里的 `STOP` 文件会结束等待。

```bash
python -m analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run \
  --stage gpu \
  --audit-id gpu2-adaptive0-nid-30min-1h \
  --frequencies 30min,1h \
  --gpus 0,1 \
  --gpu-wait
```

GPU3 上 2h 和 day 发布之后，用新的 audit id 把四个频率一起重算：

```bash
python -m analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run \
  --audit-id adaptive0-nid-four-frequency \
  --frequencies 30min,1h,2h,day \
  --workers 4 \
  --threads 4
```

那个范围会记成 `four_frequency_provisional`，仍然不是 `final_four_frequency`。
