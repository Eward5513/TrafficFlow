# MSTT 观测模型

本系列使用 CPU2 工作树和 `exp/mstt-observation-model` 分支。观测矫正目录、GPU4
调度和训练程序独立维护。

| 研究 | 模块入口 | 正式报告 |
|---|---|---|
| [局部有效渗透率与车辆抽样噪声](local_penetration/README.md) | `python -B -m analysis.mstt_observation_model.local_penetration` | `report/cpu2/<audit_id>/REPORT.md` |

各审计使用独立 ID。代码和审计产物分开提交。程序不自动提交或推送。
