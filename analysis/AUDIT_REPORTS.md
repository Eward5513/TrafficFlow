# 审计报告与原件索引

## 补充报告

[四专家解耦审计 · 20261221T193721_67f2d743](mstt_timee_loo_decoupled/report/20261221T193721_67f2d743/REPORT.md) · [CPU2 深度复核与去留判断](mstt_timee_loo_decoupled/report/20261221T193721_67f2d743/DECISION_REVIEW.md)

本批 12 项训练原件已在 CPU2 验收。复核完成 36 个日单元，训练与审计原件位置、派生目录 `decision_review/v1` 和验收范围见深度复核第 8 节。下方历史索引仅覆盖此前的远端快照。

## 历史快照

下方目录对应 `exp/mstt-functional-routing` 的旧提交 `23a457739ff7bc35d3d5e55ac36e3b0c3abebe63`。报告中的训练、验证和未完成状态均以该快照为准。

## 找回原件

从 CPU2 的输出根目录进入 `xuancheng26/training_results_3s/audits/git_history_cleanup/20261222T064051Z_765db02c765d`。`records/archive.sqlite` 的 `restore` 视图记录每次提交对应的路径和文件摘要。`HANDOFF.md` 提供按批次完整恢复、分片校验和依赖说明。

下面按批次目录列出保留的报告。用表中批次、上方旧提交、完整分支名和仓库相对路径查询。`location` 相对 CPU2 输出根目录，已包含版本目录或复用位置。

```sql
SELECT location, bytes, sha256, mode, oid FROM restore
WHERE branch = :branch AND old_commit = :old_commit
  AND batch = :batch AND path = :path
```

报告中的旧机器路径用环境变量表示。`$HISTORICAL_TMP` 指原任务的临时目录，其内容未必入过 Git。先将所需批次还原到独立临时工作树，再使用依赖原始文件的旧入口。请勿使用 `--commit-results` 或自动交付脚本重新提交这些文件。

## 报告目录

| 批次 | 分析、校验与局限 |
|---|---|
| `MSTT_day_p5_p15_speedgate_inflow_audit` | [MSTT_day_p5_p15_speedgate_inflow_audit_REPORT.md](../MSTT_day_p5_p15_speedgate_inflow_audit_REPORT.md) |
| `analysis/flow/fcd_trajectory_duration_audit` | [report.md](flow/fcd_trajectory_duration_audit/report.md) |
| `analysis/model_comparison` | [comparability_audit.md](model_comparison/comparability_audit.md) · [error_distribution.md](model_comparison/error_distribution.md) · [four_state_comparison.md](model_comparison/four_state_comparison.md) · [inflow_time_group_analysis.md](model_comparison/inflow_time_group_analysis.md) · [overall_findings.md](model_comparison/overall_findings.md) · [penetration_analysis.md](model_comparison/penetration_analysis.md) · [single_channel_comparison.md](model_comparison/single_channel_comparison.md) |
| `analysis/mstt_ad32_error_structure_audit` | [REPORT.md](mstt_ad32_error_structure_audit/REPORT.md) · [CONCLUSION.md](mstt_ad32_error_structure_audit/CONCLUSION.md) |
| `analysis/mstt_ad32_ffn128_capacity_audit` | [REPORT.md](mstt_ad32_ffn128_capacity_audit/REPORT.md) |
| `analysis/mstt_ad32_ffn256_capacity_audit` | [REPORT.md](mstt_ad32_ffn256_capacity_audit/REPORT.md) |
| `analysis/mstt_ad32_io_gate_joint_projection_audit` | [REPORT.md](mstt_ad32_io_gate_joint_projection_audit/REPORT.md) |
| `analysis/mstt_ad32_p5_p35` | [REPORT.md](mstt_ad32_p5_p35/REPORT.md) |
| `analysis/mstt_ad32_p5_p35_day_dow_audit` | [REPORT.md](mstt_ad32_p5_p35_day_dow_audit/REPORT.md) |
| `analysis/mstt_ad32_roadclass4_expert_audit` | [REPORT.md](mstt_ad32_roadclass4_expert_audit/REPORT.md) · [CONCLUSION.md](mstt_ad32_roadclass4_expert_audit/CONCLUSION.md) |
| `analysis/mstt_adaptive_capacity_heterogeneity_audit` | [REPORT.md](mstt_adaptive_capacity_heterogeneity_audit/REPORT.md) |
| `analysis/mstt_adaptive_embedding_deep_audit` | [REPORT.md](mstt_adaptive_embedding_deep_audit/REPORT.md) |
| `analysis/mstt_auto_functional_routing/report/cpu2/timee_afr_conditional_tendency_cpu2/6e36dd6ae4f9424dbe2f1e9d5e1773c4` | [REPORT.md](mstt_auto_functional_routing/report/cpu2/timee_afr_conditional_tendency_cpu2/6e36dd6ae4f9424dbe2f1e9d5e1773c4/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/cpu2/timee_afr_conditional_tendency_cpu2/6e36dd6ae4f9424dbe2f1e9d5e1773c4/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/cpu2/timee_afr_shift_cpu2/105c1ebbaeb04da193a0e8656bd1d7d7` | [REPORT.md](mstt_auto_functional_routing/report/cpu2/timee_afr_shift_cpu2/105c1ebbaeb04da193a0e8656bd1d7d7/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/cpu2/timee_afr_shift_cpu2/105c1ebbaeb04da193a0e8656bd1d7d7/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/cpu2/timee_afr_v2_frozen_router_cpu2/partial_review/64278442f7e448e580ed8c8070ddf7f7` | [REPORT.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v2_frozen_router_cpu2/partial_review/64278442f7e448e580ed8c8070ddf7f7/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v2_frozen_router_cpu2/partial_review/64278442f7e448e580ed8c8070ddf7f7/BLOCKERS.md) · [EXPORT_NOTES.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v2_frozen_router_cpu2/partial_review/64278442f7e448e580ed8c8070ddf7f7/EXPORT_NOTES.md) |
| `analysis/mstt_auto_functional_routing/report/cpu2/timee_afr_v3_cost_sensitive_router_cpu2/cc17d47e17494db88a9c3276e75e801b` | [REPORT.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v3_cost_sensitive_router_cpu2/cc17d47e17494db88a9c3276e75e801b/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v3_cost_sensitive_router_cpu2/cc17d47e17494db88a9c3276e75e801b/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/cpu2/timee_afr_v3_cost_sensitive_router_cpu2/e052d6db4ffc458b930813a75ff7a685` | [REPORT.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v3_cost_sensitive_router_cpu2/e052d6db4ffc458b930813a75ff7a685/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/cpu2/timee_afr_v3_cost_sensitive_router_cpu2/e052d6db4ffc458b930813a75ff7a685/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/gpu4/timee_afr_expert_feature_regression_stage2_gpu4/bbe31f7750e1498fa79d55a9b532d0e3` | [REPORT.md](mstt_auto_functional_routing/report/gpu4/timee_afr_expert_feature_regression_stage2_gpu4/bbe31f7750e1498fa79d55a9b532d0e3/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/gpu4/timee_afr_expert_feature_regression_stage2_gpu4/bbe31f7750e1498fa79d55a9b532d0e3/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/gpu4/timee_afr_v1_gpu4` | [REPORT.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v1_gpu4/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v1_gpu4/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/gpu4/timee_afr_v4_independent_full_representation_gpu4/cab40c2f826c4bc1b1e3d4e9ca564eea` | [REPORT.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v4_independent_full_representation_gpu4/cab40c2f826c4bc1b1e3d4e9ca564eea/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v4_independent_full_representation_gpu4/cab40c2f826c4bc1b1e3d4e9ca564eea/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/gpu4/timee_afr_v4_independent_full_representation_gpu4/f364d9cf43bb4014a7f12a3172113517` | [REPORT.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v4_independent_full_representation_gpu4/f364d9cf43bb4014a7f12a3172113517/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v4_independent_full_representation_gpu4/f364d9cf43bb4014a7f12a3172113517/BLOCKERS.md) |
| `analysis/mstt_auto_functional_routing/report/gpu4/timee_afr_v5_temporal_flatten_two_stage_gpu4/c38abd46e6174bf9a72980c051350e3d` | [REPORT.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v5_temporal_flatten_two_stage_gpu4/c38abd46e6174bf9a72980c051350e3d/REPORT.md) · [BLOCKERS.md](mstt_auto_functional_routing/report/gpu4/timee_afr_v5_temporal_flatten_two_stage_gpu4/c38abd46e6174bf9a72980c051350e3d/BLOCKERS.md) |
| `analysis/mstt_c_projection_audit` | [results/report.md](mstt_c_projection_audit/results/report.md) |
| `analysis/mstt_e_representation_expert_audit/report/gpu2/gpu2-e-representation-expert-20261211` | [REPORT.md](mstt_e_representation_expert_audit/report/gpu2/gpu2-e-representation-expert-20261211/REPORT.md) |
| `analysis/mstt_expert_specialization_audit/report/cpu2/cpu2-e-adaptive32-expert-audit-21-20261210` | [REPORT.md](mstt_expert_specialization_audit/report/cpu2/cpu2-e-adaptive32-expert-audit-21-20261210/REPORT.md) |
| `analysis/mstt_ffn_functional_specialization_audit/report/gpu1/gpu1-base-ffn-functional-p5-p15` | [REPORT.md](mstt_ffn_functional_specialization_audit/report/gpu1/gpu1-base-ffn-functional-p5-p15/REPORT.md) |
| `analysis/mstt_flow_stock_tsf_cpu_audit` | [REPORT.md](mstt_flow_stock_tsf_cpu_audit/REPORT.md) |
| `analysis/mstt_id_joint_audit` | [REPORT.md](mstt_id_joint_audit/REPORT.md) · [REPORT_auto.md](mstt_id_joint_audit/REPORT_auto.md) |
| `analysis/mstt_id_pretrain` | [REPORT.md](mstt_id_pretrain/REPORT.md) |
| `analysis/mstt_id_pretrain_ffn96` | [REPORT.md](mstt_id_pretrain_ffn96/REPORT.md) · [REPORT_auto.md](mstt_id_pretrain_ffn96/REPORT_auto.md) |
| `analysis/mstt_independent_gate_diagnostics_20261203` | [EXTRACTION_REPORT.md](mstt_independent_gate_diagnostics_20261203/EXTRACTION_REPORT.md) |
| `analysis/mstt_input_normalization_audit_20261202` | [NORMALIZATION_AUDIT_REPORT.md](mstt_input_normalization_audit_20261202/NORMALIZATION_AUDIT_REPORT.md) |
| `analysis/mstt_level4_diagnostics_20261202` | [EXTRACTION_REPORT.md](mstt_level4_diagnostics_20261202/EXTRACTION_REPORT.md) · [monitoring_limitations.md](mstt_level4_diagnostics_20261202/monitoring_limitations.md) |
| `analysis/mstt_mixed_norm_e_diagnostics_20261202` | [EXTRACTION_REPORT.md](mstt_mixed_norm_e_diagnostics_20261202/EXTRACTION_REPORT.md) |
| `analysis/mstt_nid_deep_audit` | [REPORT.md](mstt_nid_deep_audit/REPORT.md) |
| `analysis/mstt_peak_offpeak_expert_audit/report/gpu1/gpu1-peak-offpeak-de-p5-p15` | [REPORT.md](mstt_peak_offpeak_expert_audit/report/gpu1/gpu1-peak-offpeak-de-p5-p15/REPORT.md) |
| `analysis/mstt_raw_scale_fixed_divisor_clip50_diagnostics_20261203` | [EXTRACTION_REPORT.md](mstt_raw_scale_fixed_divisor_clip50_diagnostics_20261203/EXTRACTION_REPORT.md) |
| `analysis/mstt_road_dow_tod32/report` | [REPORT.md](mstt_road_dow_tod32/report/REPORT.md) |
| `analysis/mstt_road_pattern_nid_audit` | [REPORT.md](mstt_road_pattern_nid_audit/REPORT.md) |
| `analysis/mstt_road_tod32_nid32/report` | [REPORT.md](mstt_road_tod32_nid32/report/REPORT.md) |
| `analysis/mstt_shared_spatial_qk_audit/report/cpu2/cpu2-e-shared-spatial-qk-20261211` | [REPORT.md](mstt_shared_spatial_qk_audit/report/cpu2/cpu2-e-shared-spatial-qk-20261211/REPORT.md) |
| `analysis/mstt_spatial_attention_structure_audit/report/cpu2/cpu2-e-spatial-structure-20261211` | [REPORT.md](mstt_spatial_attention_structure_audit/report/cpu2/cpu2-e-spatial-structure-20261211/REPORT.md) · [BLOCKERS.md](mstt_spatial_attention_structure_audit/report/cpu2/cpu2-e-spatial-structure-20261211/BLOCKERS.md) |
| `analysis/mstt_spatial_qk_low_rank_audit/report/cpu2/cpu2-e-qk-low-rank-20261211` | [REPORT.md](mstt_spatial_qk_low_rank_audit/report/cpu2/cpu2-e-qk-low-rank-20261211/REPORT.md) · [BLOCKERS.md](mstt_spatial_qk_low_rank_audit/report/cpu2/cpu2-e-qk-low-rank-20261211/BLOCKERS.md) |
| `analysis/mstt_spatial_qkvo_functional_sharing_audit/report/cpu2/cpu2-e-qkvo-functional-sharing-20261212` | [REPORT.md](mstt_spatial_qkvo_functional_sharing_audit/report/cpu2/cpu2-e-qkvo-functional-sharing-20261212/REPORT.md) · [BLOCKERS.md](mstt_spatial_qkvo_functional_sharing_audit/report/cpu2/cpu2-e-qkvo-functional-sharing-20261212/BLOCKERS.md) |
| `analysis/mstt_spatiotemporal_representation_audit` | [REPORT.md](mstt_spatiotemporal_representation_audit/REPORT.md) |
| `analysis/mstt_temporal_channel_scaling_audit` | [REPORT.md](mstt_temporal_channel_scaling_audit/REPORT.md) |
| `analysis/mstt_temporal_dominant_channel_deep_audit` | [REPORT.md](mstt_temporal_dominant_channel_deep_audit/REPORT.md) · [CONCLUSION.md](mstt_temporal_dominant_channel_deep_audit/CONCLUSION.md) |
| `analysis/mstt_temporal_identity_compression_audit` | [REPORT.md](mstt_temporal_identity_compression_audit/REPORT.md) |
| `analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu1-adaptive0-nid-four-frequency` | [REPORT.md](mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu1-adaptive0-nid-four-frequency/REPORT.md) · [BLOCKERS.md](mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu1-adaptive0-nid-four-frequency/BLOCKERS.md) |
| `analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu2-adaptive0-nid-30min-1h` | [REPORT.md](mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu2-adaptive0-nid-30min-1h/REPORT.md) · [BLOCKERS.md](mstt_temporal_mix_e_adaptive0_nid_audit/report/gpu2-adaptive0-nid-30min-1h/BLOCKERS.md) |
| `analysis/mstt_temporal_mix_e_stage2_audit/report/gpu3-stage2-st24-pe8-full` | [REPORT.md](mstt_temporal_mix_e_stage2_audit/report/gpu3-stage2-st24-pe8-full/REPORT.md) |
| `analysis/mstt_time_decomposition/report` | [REPORT.md](mstt_time_decomposition/report/REPORT.md) · [FULL_REPORT.md](mstt_time_decomposition/report/FULL_REPORT.md) |
| `analysis/mstt_time_expert_spatial_audit/report/gpu4/gpu4-time-expert-p5-p15-20261211` | [REPORT.md](mstt_time_expert_spatial_audit/report/gpu4/gpu4-time-expert-p5-p15-20261211/REPORT.md) |
| `analysis/mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2` | [1h/REPORT.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/1h/REPORT.md) · [2h/REPORT.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/2h/REPORT.md) · [30min/REPORT.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/30min/REPORT.md) · [REPORT.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/REPORT.md) · [day/REPORT.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/day/REPORT.md) · [1h/VALIDATION.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/1h/VALIDATION.md) · [2h/VALIDATION.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/2h/VALIDATION.md) · [30min/VALIDATION.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/30min/VALIDATION.md) · [day/VALIDATION.md](mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/day/VALIDATION.md) |
| `analysis/mstt_tod_hourly_cpu_audit` | [REPORT.md](mstt_tod_hourly_cpu_audit/REPORT.md) |
| `analysis/mstt_workday_holiday_cpu_audit` | [REPORT.md](mstt_workday_holiday_cpu_audit/REPORT.md) |
| `analysis/mstt_zscore_clip50_diagnostics_20261203` | [EXTRACTION_REPORT.md](mstt_zscore_clip50_diagnostics_20261203/EXTRACTION_REPORT.md) |
| `analysis/mstt_zscore_no_clip_diagnostics_20261202` | [EXTRACTION_REPORT.md](mstt_zscore_no_clip_diagnostics_20261202/EXTRACTION_REPORT.md) |
| `dataset/xuancheng26/audit/raw_six_quantities_20261117_153514` | [REPORT.md](../dataset/xuancheng26/audit/raw_six_quantities_20261117_153514/REPORT.md) |
