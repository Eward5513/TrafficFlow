# 结论

证据等级：已有直接数值证据；存在较强统计关联；仅为机制假设；当前证据不足。

D 组四频率等权 inflow MAE 是 2.4394。四个频率分别是 30min 2.4520、1h 2.4435、2h 2.4170、day 2.4452。整体有符号误差约为 -0.50 到 -0.60，预测偏低。证据：`global_error_summary.csv`，等级：已有直接数值证据。

- 主要误差来源：D8–D10 贡献约 63% 的绝对误差。互斥单元里最大的一类是高流量路、观测 inflow 只有 1–4、并且相对小时均值偏高或处于典型范围。这是直接数值证据，排序在 `joint_error_concentration.csv`。低流量路的 WAPE 很高，绝对贡献很小。
- 最困难的状态：训练小时分布之上的高流量。`historical_shrinkage_summary.csv` 给出更接近历史均值的比例和有符号误差。beta 小于 1 是直接证据，单凭它还不能叫做过平滑。
- 误差最大的样本：`error_concentration.csv` 的 road_time top 0.1%、1%、5%。
- 跨种子：均方误差里稳定项和采样项的份额在 `cross_seed_squared_error_decomposition.csv`。五种子均值只是离线诊断。
- 历史依赖：小时、TOD 和全天先验的误差在 `historical_prior_baselines.csv`。模型相对这些先验的差值是直接证据。
- 观测充分时：`error_by_observed_inflow.csv` 的 `>=20` 行。若这里的 beta 和有符号误差仍然偏向历史均值，偏差就不是单纯的零观测问题。
- 渗透率：真实流量几乎不变时，上升和下降当期的有符号误差在 `penetration_switch_direction.csv`。这是分层后的统计关联，不是因果分解出来的误差份额。
- 门控：已完成频率的 A−D 全局差值和分组恒等式在 `gate_vs_d_paired_errors.csv` 与 `gate_vs_d_error_contributions.csv`。训练期门控曲线缺失。隐藏层过平滑没有全量重放。
- D-post：`projection_vs_d_paired_errors.csv`。它只改投影。B 还换了训练出来的权重。若 D-post 变好而 B 变差，训练机制是一个候选解释，不是唯一原因。
- 值得继续投入的方向以贡献表里稳定、样本数足够、而且简单先验和观测反推都没接住的单元为准。未完成频率不进入这个排序。

QC：PASS 13，FAIL 0，WARNING 0，NOT_APPLICABLE 1。

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
