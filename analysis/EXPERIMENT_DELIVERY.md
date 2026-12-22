# 训练、审计与实验索引

正式根为 CPU2 输出根下的 `xuancheng26/training_results_3s/`。训练先发布到执行机输出根，随即按相同相对路径逐文件归档。GPU4 大文件、缓存与暂存使用 CPU2 挂载，调度锁保留在本机。客户端在启动前核实 `TRAFFICFLOW_CPU2_OUTPUT_ROOT` 指向实际 NFS 输出根，若本机输出根本身即 CPU2 挂载可省略。导出源须可解析为 CPU2，使用地址别名时由管理员按挂载核实并设置 `TRAFFICFLOW_CPU2_MOUNT_SOURCE` 为准确的导出源。挂载异常时停止，保留源与控制记录。

## 目录与检索

```text
datasets/<dataset_id>/physical_<version>/<model>/in_<input>__out_<target>/<observation_key>/<experiment_id>/
    seed_<model_seed>/<run_id>/                 历史，只读或按原任务恢复
    training/seed_<model_seed>/<run_id>/        新正式训练
    audit/<审计名>/<批次ID>/<代次ID>/            单实验审计
audits/<模块>/<批次ID>/products/report/all/<代次ID>/  不可拆分比较或独立审计
registry/experiment_delivery/objects/<键>/verified.json
```

历史控制 `datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_adaptive32_projected_all_monitor/seed_42/20261203T051221_6051f452/` 保持原样。相同前缀下新实验用 `<experiment_id>/training/seed_101/<run_id>/` 和 `<experiment_id>/audit/<审计名>/<批次ID>/<代次ID>/`。固定档保留 `fixed_uniform` 与 `p05`。四频分别保留 `variable_30min_p5_p15`、`variable_1h_p5_p15`、`variable_2h_p5_p15`、`variable_day_p5_p15` 及各自的 `p5_p15`。其他区间由正式配置生成。模型种子与训练、评估采样种子独立。

从 [本分支索引](EXPERIMENT_INDEX.md) 查完整路径、批次和代次。批量任务将共同批次通过 `TRAFFICFLOW_BATCH_ID` 传给每个子任务，单次训练缺省用运行号。MSTT 直跑恢复时可同时给出已锁定的 `--run-id` 和 `--result-rel`，必须与数据集、任务和模型种子一致。审计使用既定 revision 或 `TRAFFICFLOW_AUDIT_GENERATION`，无版本的交付按内容区分。每个独立任务使用独立工作目录。不要并发复用同一写入代次。共享清单的 `identity.runs` 按原始运行相对路径列出各训练身份及回执。仅有内部键的审计用仓外 `TRAFFICFLOW_AUDIT_SOURCES` JSON 的 `runs` 数组明确传入完整相对路径。分频可独立验收时逐频交付，共同比较再交付一次。

## 交付和恢复

- 新任务锁定 `result_rel`。旧任务用持久化路径，缺失时按完整身份检查新旧候选，遇冲突停下核对。发布、归档、索引和本地提交分别恢复。正式发布后先复用运行并通过原验收，切勿为补归档重训。CPU2 同位置原位核验，跨盘中断从已校验文件继续。
- 完整原件留在 CPU2。报告须说明问题、配置、对照、指标、范围、关键结果、反例、局限、失败和缺失，保留分频正文。科学 QC 与原件完整性分开记录。无报告和部分失败也登记索引。只允许原有提交权限范围内的报告和本批索引行进入本地提交。关闭提交不关闭登记，旧 pending 失效。推送由用户执行。
- 控制记录在临时根下 `trafficflow/control/delivery/<工作树键>/<记录键>.json`。用 `experiment_delivery.retry` 按记录键补交，保留原分支、版本和批次。遇到人工修改先解决冲突。后补本地提交仍需原入口授权。清理前确认正式副本和 CPU2 回执。
- 读取已核验的新证据可将 `TRAFFICFLOW_EVIDENCE_MAP` 指向外部 JSON，按仓库逻辑路径提供回执字段及 `member`。历史查询遵循 [本分支历史索引](AUDIT_REPORTS.md) 的旧提交和只读 restore 视图，核对批次、路径、位置、大小和摘要。功能路由解耦补交按独立回执，信号上下界交付版按移植清单。生成版单独按原始代次读取。

## 一次性例外

以后仅在用户另行明确指定实验、批次和审计数据范围时，单独编写一次性交付指令。从 CPU2 索引核验版本及清单，在隔离位置准备选定原件，保留完整 CPU2 归档。排除训练原件、凭据及其他任务。独立数据提交与代码、报告和索引分开。大文件按平台限制无损切片，单片最多 90,000,000 字节，记录顺序、原始大小和摘要并实际重组验证，每个提交不超过 2 GB。该次授权不延续，实际推送仍需另行明确授权。
