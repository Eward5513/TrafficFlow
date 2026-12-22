# Adaptive32 误差结构审计

## 1. 审计对象与实验口径

主模型是 D 组 `state_aux_gate_adaptive32_projected_all_monitor`，四个频率都使用 inflow 最优 checkpoint。resolved config 的 `clip_grad_norm` 是 5。A 组是 `ad32_tsf_io_gate`，B 组是 `ad32_joint_obs_lower_projection`。调度器里尚未结束的频率保持 pending，不读半成品。

已完成：30min, 1h, 2h, day。未纳入：B 2h, A day, B day。

每个测试种子是 5 天 × 277 窗 × 1406 路 = 1,947,310 个道路时间片。五个种子的标签按 date + target_slot + road_index 对齐。WAPE 沿用仓库定义，是百分数。历史矩只来自 20 个训练日的 `full_raw`。`speed_observation_count` 是 1 秒 FCD 快照条数，同一辆车的重复快照会计多次，不是独立车辆数。渗透率是生成日程里的分段抽样概率，不是事后用全量标签算出的局部比率，模型推理时也拿不到这个概率。

## 2. 全局误差结构

- D 1h inflow MAE 2.4435，RMSE 4.5998，WAPE 20.2979%，有符号误差 -0.6008。证据 `global_error_summary.csv`。
- D 2h inflow MAE 2.4170，RMSE 4.5179，WAPE 20.0777%，有符号误差 -0.5309。证据 `global_error_summary.csv`。
- D 30min inflow MAE 2.4520，RMSE 4.6376，WAPE 20.3686%，有符号误差 -0.5036。证据 `global_error_summary.csv`。
- D day inflow MAE 2.4452，RMSE 4.5370，WAPE 20.3124%，有符号误差 -0.5962。证据 `global_error_summary.csv`。
四个频率等权 inflow MAE 是 2.4394。

## 3. 道路异质性及误差集中度

- 30min：绝对误差最大的 1% 道路时间片贡献总绝对误差 0.099。D10 MAE 6.4575，有符号误差 -2.3472；D1 MAE 0.0101，WAPE 24551.0698%。D8–D10 的绝对误差贡献 0.631。
- 1h：绝对误差最大的 1% 道路时间片贡献总绝对误差 0.097。D10 MAE 6.4152，有符号误差 -2.3248；D1 MAE 0.0123，WAPE 29863.0915%。D8–D10 的绝对误差贡献 0.630。
- 2h：绝对误差最大的 1% 道路时间片贡献总绝对误差 0.095。D10 MAE 6.2333，有符号误差 -1.9751；D1 MAE 0.0130，WAPE 31584.2278%。D8–D10 的绝对误差贡献 0.626。
- day：绝对误差最大的 1% 道路时间片贡献总绝对误差 0.093。D10 MAE 6.3004，有符号误差 -1.9528；D1 MAE 0.0163，WAPE 39415.2069%。D8–D10 的绝对误差贡献 0.626。
D1 的 WAPE 很大，是因为这些路的真实 inflow 接近 0，分母很小。它们的绝对误差贡献远小于 D8–D10。D10 的有符号误差为负，高流量路被系统性低估。

## 4. 时间与日期

日期、小时和 TOD 的完整行在 `error_by_date.csv`、`error_by_hour.csv`、`error_by_tod.csv`。下面只列出各频率 D 组 inflow 有符号误差绝对值最大的小时。

- 30min 小时 9 的有符号误差 -1.4617，MAE 3.5736。
- 1h 小时 9 的有符号误差 -1.5750，MAE 3.4634。
- 2h 小时 9 的有符号误差 -1.6193，MAE 3.5390。
- day 小时 9 的有符号误差 -1.5312，MAE 3.2741。

## 5. 历史异常与向均值收缩

beta 是 `sum((y-μ)(ŷ-μ)) / sum((y-μ)^2)`，没有截距。它小于 1 只说明沿真实偏离方向的整体响应不足，不单独证明过平滑。

- 30min 全体 beta 0.450，带截距斜率 0.449，截距 0.006，Pearson 0.697，std(dp)/std(dt) 0.645。异常高流量里预测更接近小时均值的比例 0.949，落在均值和真值之间的比例 0.714，有符号误差 -5.8006。异常低流量更接近均值的比例 0.982，有符号误差 4.7342。
- 1h 全体 beta 0.466，带截距斜率 0.469，截距 -0.145，Pearson 0.704，std(dp)/std(dt) 0.666。异常高流量里预测更接近小时均值的比例 0.952，落在均值和真值之间的比例 0.687，有符号误差 -5.8421。异常低流量更接近均值的比例 0.977，有符号误差 4.4662。
- 2h 全体 beta 0.498，带截距斜率 0.500，截距 -0.092，Pearson 0.714，std(dp)/std(dt) 0.700。异常高流量里预测更接近小时均值的比例 0.938，落在均值和真值之间的比例 0.660，有符号误差 -5.5000。异常低流量更接近均值的比例 0.972，有符号误差 4.3609。
- day 全体 beta 0.553，带截距斜率 0.558，截距 -0.240，Pearson 0.716，std(dp)/std(dt) 0.780。异常高流量里预测更接近小时均值的比例 0.921，落在均值和真值之间的比例 0.666，有符号误差 -5.1105。异常低流量更接近均值的比例 0.929，有符号误差 3.7994。

## 6. 直接观测

- 30min 当前观测 inflow 为 0 的样本 MAE 0.8484，绝对误差贡献 0.208。观测至少 20 的 MAE 12.9553，贡献 0.001。种子 42 上，小时均值 MAE 3.2902，已知日程 p 的观测反推 MAE 6.2162。反推不是可部署模型，也不是性能上界。
- 1h 当前观测 inflow 为 0 的样本 MAE 0.8668，绝对误差贡献 0.214。观测至少 20 的 MAE 13.2320，贡献 0.001。种子 42 上，小时均值 MAE 3.2902，已知日程 p 的观测反推 MAE 6.1386。反推不是可部署模型，也不是性能上界。
- 2h 当前观测 inflow 为 0 的样本 MAE 0.8276，绝对误差贡献 0.204。观测至少 20 的 MAE 11.5859，贡献 0.002。种子 42 上，小时均值 MAE 3.2902，已知日程 p 的观测反推 MAE 5.7978。反推不是可部署模型，也不是性能上界。
- day 当前观测 inflow 为 0 的样本 MAE 0.8531，绝对误差贡献 0.208。观测至少 20 的 MAE 11.5220，贡献 0.002。种子 42 上，小时均值 MAE 3.2902，已知日程 p 的观测反推 MAE 5.7877。反推不是可部署模型，也不是性能上界。

## 7. 渗透率

分组和切换曲线在 `error_by_penetration.csv` 与 `penetration_switch_event_study.csv`。切换后的序列没有套一个恢复时间；表里的 lag 是描述，不是估计出来的恢复步数。方向分层在 `penetration_switch_direction.csv`，它控制了真实流量是否变化和道路等级，仍然是关联而不是因果。

- 30min 渗透率上升且真实流量基本不变的切换当期，有符号误差 -0.0467，MAE 0.7607。下降且流量基本不变时，有符号误差 -0.0476，MAE 0.7197。正的有符号误差才会支持“渗透率升高被当成流量升高”。这里看到的是小幅负偏差，不能把切换解释成误差的主因。
- 1h 渗透率上升且真实流量基本不变的切换当期，有符号误差 -0.1510，MAE 0.7613。下降且流量基本不变时，有符号误差 -0.0763，MAE 0.7010。正的有符号误差才会支持“渗透率升高被当成流量升高”。这里看到的是小幅负偏差，不能把切换解释成误差的主因。
- 2h 渗透率上升且真实流量基本不变的切换当期，有符号误差 -0.1831，MAE 0.7227。下降且流量基本不变时，有符号误差 -0.1246，MAE 0.7341。正的有符号误差才会支持“渗透率升高被当成流量升高”。这里看到的是小幅负偏差，不能把切换解释成误差的主因。
- day 没有日内渗透率切换。日尺度的分段长度是一整天，切换只发生在日界，测试窗不跨日，所以切换当期为空，不补造。

## 8. 跨采样种子

平方误差分解使用 ddof=0，并且只改变测试采样，不改变训练权重。它不能写成 MAE 的分解。

- 30min 稳定项占均方误差 0.915，采样敏感项占 0.085，恒等式最大绝对差 0.000000。五种子平均 MAE 2.4520，五种子均值预测的 MAE 2.3401。五种子全部高估的道路时间片比例 0.311，全部低估 0.466。
- 1h 稳定项占均方误差 0.913，采样敏感项占 0.087，恒等式最大绝对差 0.000000。五种子平均 MAE 2.4435，五种子均值预测的 MAE 2.3305。五种子全部高估的道路时间片比例 0.390，全部低估 0.388。
- 2h 稳定项占均方误差 0.903，采样敏感项占 0.097，恒等式最大绝对差 0.000000。五种子平均 MAE 2.4170，五种子均值预测的 MAE 2.2937。五种子全部高估的道路时间片比例 0.366，全部低估 0.397。
- day 稳定项占均方误差 0.906，采样敏感项占 0.094，恒等式最大绝对差 0.000000。五种子平均 MAE 2.4452，五种子均值预测的 MAE 2.3308。五种子全部高估的道路时间片比例 0.244，全部低估 0.546。

## 9. 互斥高误差单元

下面的单元来自道路带 × 小时偏离 × 观测带，彼此不重叠。边际分组的贡献没有相加。

- 30min 前五名：D8-D10|above_history|obs_1-4 贡献 0.230，MAE 8.7610，n=626873；D8-D10|typical|obs_1-4 贡献 0.215，MAE 4.0105，n=1277259；D6-D7|typical|obs_1-4 贡献 0.083，MAE 2.7047，n=728639；D6-D7|above_history|obs_1-4 贡献 0.072，MAE 5.4260，n=317883；D8-D10|below_history|obs_1-4 贡献 0.071，MAE 7.8979，n=214536。
- 1h 前五名：D8-D10|above_history|obs_1-4 贡献 0.232，MAE 8.7234，n=633383；D8-D10|typical|obs_1-4 贡献 0.218，MAE 4.0528，n=1277200；D6-D7|typical|obs_1-4 贡献 0.081，MAE 2.6862，n=719179；D6-D7|above_history|obs_1-4 贡献 0.073，MAE 5.5418，n=314607；D8-D10|below_history|obs_1-4 贡献 0.069，MAE 7.6184，n=215151。
- 2h 前五名：D8-D10|typical|obs_1-4 贡献 0.223，MAE 4.1161，n=1275446；D8-D10|above_history|obs_1-4 贡献 0.215，MAE 8.1707，n=619225；D6-D7|typical|obs_1-4 贡献 0.087，MAE 2.7686，n=740359；D6-D7|above_history|obs_1-4 贡献 0.074，MAE 5.3304，n=324961；D8-D10|below_history|obs_1-4 贡献 0.069，MAE 7.5479，n=214209。
- day 前五名：D8-D10|typical|obs_1-4 贡献 0.246，MAE 4.5912，n=1273909；D8-D10|above_history|obs_1-4 贡献 0.190，MAE 7.4744，n=605355；D6-D7|typical|obs_1-4 贡献 0.089，MAE 2.9046，n=728439；D6-D7|above_history|obs_1-4 贡献 0.073，MAE 5.2341，n=330834；D8-D10|below_history|obs_1-4 贡献 0.060，MAE 6.9154，n=207584。

## 10. A 组门控

H0 是进入 TSF 的完整嵌入，H1 是 TSF 输出。门值不能直接读成观测信息占比。`tsf_io_gate_epochs.jsonl` 不在已完成运行的监控目录里，训练过程的门控曲线记为 missing，不用最终权重回放冒充。验证集上的常数门干预沿用已保存的 `tsf_io_gate_interventions.jsonl`。

- 30min A−D inflow MAE 差值 0.0306。A 更好的样本比例 0.610，更差 0.390。D 的 beta 0.450，A 的 beta 0.459。分组贡献和恒等式在 `gate_vs_d_error_contributions.csv`。
- 1h A−D inflow MAE 差值 0.0550。A 更好的样本比例 0.627，更差 0.373。D 的 beta 0.466，A 的 beta 0.441。分组贡献和恒等式在 `gate_vs_d_error_contributions.csv`。
- 2h A−D inflow MAE 差值 0.0165。A 更好的样本比例 0.545，更差 0.455。D 的 beta 0.498，A 的 beta 0.496。分组贡献和恒等式在 `gate_vs_d_error_contributions.csv`。
- day：A 未完成。

## 11. B 组与 D-post

D-post 用 D 已保存的 Head 输出和权重，在推理时改成联合下界投影，不改参数。B 是用联合约束训练出来的另一组权重。训练期活跃约束探针因 quantile 的设备不一致失败，不能从最终 checkpoint 恢复，表里记为 not_recoverable。

- 30min D-post 相对 D 的 inflow MAE 差值 -0.0032。B 相对 D 的差值 0.1237，状态 complete。
- 1h D-post 相对 D 的 inflow MAE 差值 -0.0016。B 相对 D 的差值 0.0344，状态 complete。
- 2h D-post 相对 D 的 inflow MAE 差值 -0.0020。B 相对 D 的差值 missing，状态 。
- day D-post 相对 D 的 inflow MAE 差值 -0.0054。B 相对 D 的差值 missing，状态 。

## 12. 案例

案例按预先写好的排序选取，同一道路不重复。图在 `figures/<frequency>/`，索引是 `case_index.csv`。每张图含真实 inflow、种子 42 的部分观测、训练小时均值和标准差、D 的五种子范围，以及该频率已经完成的 A、B 和 D-post。

## 13. 还没有回答的部分

未完成的 A/B 频率没有四频率等权结论。全测试集的隐藏表征重放没有做；保存的预测里没有 H0/H1。训练期联合投影的活跃集不可恢复。实现采样比例如果要和日程 p 区分，需要车辆级抽样名单，本次没有把它算进模型输入。

## 14. QC

- PASS d_frequencies: 30min,1h,2h,day
- PASS clip_grad_norm: [{'D': 5.0, 'A': 5.0, 'B': 5.0}, {'D': 5.0, 'A': 5.0, 'B': 5.0}, {'D': 5.0, 'A': 5.0}, {'D': 5.0}]
- PASS cells_per_seed: [1947310.0]
- PASS mae_matches_saved_metrics: max abs gap 0.0
- PASS train_only_hourly_mean: [0.0, 0.0, 0.0, 0.0]
- PASS squared_error_identity: [1.790567694e-12, 1.058708676e-12, 1.421085472e-12, 1.399769189e-12]
- PASS a_minus_d_identity: [3.947691639e-09, 1.123708449e-09, 1.057254263e-09]
- PASS equality_projection_replay: [3.051757812e-05, 3.051757812e-05, 3.051757812e-05, 3.051757812e-05]
- NOT_APPLICABLE checkpoint_parameter_hash: the projection diagnostic uses saved head outputs and weights and does not load or rewrite checkpoint parameters
- PASS no_gpu_no_training: process uses CPU numpy/torch only; no optimizer step
- PASS no_smoke: coverage rows come from the scheduler and saved test predictions
- PASS large_samples_not_in_git: per-sample npz files are under training_results_3s/audits on the data disk
- PASS worker_failures: []
- PASS exclusive_contribution_sum: 30min D sum=0.9999999999304332

合计 PASS 13，FAIL 0，WARNING 0，NOT_APPLICABLE 1。

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
