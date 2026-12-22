# E + Adaptive32 专家分化诊断

问题：E 的 `Value32 | NID16 | Time16 | Adaptive32` 里，已观察到的道路和时间依赖更靠近 Spatial Attention Q/K、Temporal Attention Q/K、FFN，还是仍适合维持共享。
Time16 与 Adaptive32 的联合置零只用来看二者的互补，不重复 A–E 的时间表分解，也不把冻结替换写成已经训练过的专家。

## 证据读法

验证集和测试集分开读。Spatial Q/K 只用同一 split、同一频率里同时有早↔晚交换和早/晚梯度的结果，并且 Q、K、V、O、FFN 各自至少两个有效梯度配对。Temporal Q/K 只用同一 split、同一频率的道路类交换和道路类梯度。零范数、非有限值和缺梯度不进分母。窗口总数不能补某个模块的配对数。这不是显著性检验。测试集方向相反或证据不足时，不与验证集平均。

验证集候选：证据不足。
验证集空间交换差 4.088018，交换分母 40，spatial_q 分母 20，spatial_k 分母 20，ffn 分母 20，spatial_v 分母 20，spatial_o 分母 20。
验证集时间交换差 -0.013714，交换分母 60，temporal_q 分母 360，temporal_k 分母 360，ffn 分母 360。
测试集：证据不足。
测试集读法：待干预验证。
测试集空间交换差 2.889885，交换分母 40，spatial_q 分母 20，spatial_k 分母 20。
测试集时间交换差 -0.210980，交换分母 60，temporal_q 分母 360，temporal_k 分母 360。
时段轴 FFN 的负余弦不低于 Q/K，目前只有梯度线索。

## 逐频

### 30min
- validation 早→晚：cross−same 2.789829，分母 5。
- validation 晚→早：cross−same 6.047239，分母 5。
- validation 平峰对照：cross−same 缺测，分母 0。
- validation 时间交换：cross−same -0.244809，窗口分母 15，有效道路 1152。
- validation 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- validation 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
- test 早→晚：cross−same 1.391512，分母 5。
- test 晚→早：cross−same 3.874313，分母 5。
- test 平峰对照：cross−same 缺测，分母 0。
- test 时间交换：cross−same -0.151366，窗口分母 15，有效道路 1152。
- test 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- test 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
### 1h
- validation 早→晚：cross−same 2.139615，分母 5。
- validation 晚→早：cross−same 7.614005，分母 5。
- validation 平峰对照：cross−same 缺测，分母 0。
- validation 时间交换：cross−same -0.129008，窗口分母 15，有效道路 1152。
- validation 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- validation 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
- test 早→晚：cross−same 0.942921，分母 5。
- test 晚→早：cross−same 5.228916，分母 5。
- test 平峰对照：cross−same 缺测，分母 0。
- test 时间交换：cross−same -0.207772，窗口分母 15，有效道路 1152。
- test 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- test 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
### 2h
- validation 早→晚：cross−same 3.811910，分母 5。
- validation 晚→早：cross−same 3.247524，分母 5。
- validation 平峰对照：cross−same 缺测，分母 0。
- validation 时间交换：cross−same 0.337537，窗口分母 15，有效道路 1152。
- validation 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- validation 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
- test 早→晚：cross−same 1.482112，分母 5。
- test 晚→早：cross−same 4.270829，分母 5。
- test 平峰对照：cross−same 缺测，分母 0。
- test 时间交换：cross−same -0.189586，窗口分母 15，有效道路 1152。
- test 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- test 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
### day
- validation 早→晚：cross−same 1.031787，分母 5。
- validation 晚→早：cross−same 6.022231，分母 5。
- validation 平峰对照：cross−same 缺测，分母 0。
- validation 时间交换：cross−same -0.018578，窗口分母 15，有效道路 1152。
- validation 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- validation 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。
- test 早→晚：cross−same 1.560253，分母 5。
- test 晚→早：cross−same 4.368227，分母 5。
- test 平峰对照：cross−same 缺测，分母 0。
- test 时间交换：cross−same -0.295198，窗口分母 15，有效道路 1152。
- test 早/晚梯度 spatial_q 有效 5，spatial_k 有效 5，ffn 有效 5，spatial_v 有效 5，spatial_o 有效 5。
- test 道路类别对 6，temporal_q 有效 90，temporal_k 有效 90，ffn 有效 90。

## 21 项

- `relations`：relations，分母 {'train_days': 20, 'roads': 1406, 'directed_edges': 3877}。
- `adaptive_static/30min`：adaptive_static，分母 {'parameters': 539904, 'roads': 1406}。
- `adaptive_static/1h`：adaptive_static，分母 {'parameters': 539904, 'roads': 1406}。
- `adaptive_static/2h`：adaptive_static，分母 {'parameters': 539904, 'roads': 1406}。
- `adaptive_static/day`：adaptive_static，分母 {'parameters': 539904, 'roads': 1406}。
- `adaptive_ablate/30min`：adaptive_ablate，分母 {'rows': 540, 'denominator': 759240, 'channels': {'inflow': 2.427791118621826, 'outflow': 2.423267364501953, 'accumulation_start': 0.7691700458526611, 'accumulation_end': 0.7869455814361572}, 'inflow_mae': 2.427791118621826, 'by_seed_inflow_mae': {'42': 2.6795741518338523, '43': 2.6796216434902616, '44': 2.6508443819151983, '45': 2.6768800616264343, '46': 2.6985000636842518}, 'aggregation': 'element mean inside the capped sample; seeds then averaged with equal weight', 'scope': 'capped_sample_not_full_test'}。
- `adaptive_ablate/1h`：adaptive_ablate，分母 {'rows': 540, 'denominator': 759240, 'channels': {'inflow': 2.431673526763916, 'outflow': 2.426502227783203, 'accumulation_start': 0.74909508228302, 'accumulation_end': 0.7687859535217285}, 'inflow_mae': 2.431673526763916, 'by_seed_inflow_mae': {'42': 2.643340746561686, '43': 2.661867870224847, '44': 2.6638962229092917, '45': 2.6617448263698154, '46': 2.673376282056173}, 'aggregation': 'element mean inside the capped sample; seeds then averaged with equal weight', 'scope': 'capped_sample_not_full_test'}。
- `adaptive_ablate/2h`：adaptive_ablate，分母 {'rows': 540, 'denominator': 759240, 'channels': {'inflow': 2.484238624572754, 'outflow': 2.4801669120788574, 'accumulation_start': 0.7545852065086365, 'accumulation_end': 0.7769071459770203}, 'inflow_mae': 2.484238624572754, 'by_seed_inflow_mae': {'42': 2.7582820455233255, '43': 2.6940345962842307, '44': 2.6747556063863964, '45': 2.6998425589667425, '46': 2.6865886516041226}, 'aggregation': 'element mean inside the capped sample; seeds then averaged with equal weight', 'scope': 'capped_sample_not_full_test'}。
- `adaptive_ablate/day`：adaptive_ablate，分母 {'rows': 540, 'denominator': 759240, 'channels': {'inflow': 2.387906074523926, 'outflow': 2.382706880569458, 'accumulation_start': 0.7442510724067688, 'accumulation_end': 0.7662445306777954}, 'inflow_mae': 2.387906074523926, 'by_seed_inflow_mae': {'42': 2.635414547390408, '43': 2.636744625038571, '44': 2.609349184566074, '45': 2.6275616553094654, '46': 2.638971361849043}, 'aggregation': 'element mean inside the capped sample; seeds then averaged with equal weight', 'scope': 'capped_sample_not_full_test'}。
- `attention_replay/30min`：attention_replay，分母 {'replay_rows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `attention_replay/1h`：attention_replay，分母 {'replay_rows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `attention_replay/2h`：attention_replay，分母 {'replay_rows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `attention_replay/day`：attention_replay，分母 {'replay_rows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `attention_swap/30min`：attention_swap，分母 {'spatial_morning_to_evening': 10, 'spatial_evening_to_morning': 10, 'spatial_offpeak_control': 0, 'temporal_included': 30, 'temporal_valid_roads': 1152, 'scope': 'stratified_sample_not_full_test'}。
- `attention_swap/1h`：attention_swap，分母 {'spatial_morning_to_evening': 10, 'spatial_evening_to_morning': 10, 'spatial_offpeak_control': 0, 'temporal_included': 30, 'temporal_valid_roads': 1152, 'scope': 'stratified_sample_not_full_test'}。
- `attention_swap/2h`：attention_swap，分母 {'spatial_morning_to_evening': 10, 'spatial_evening_to_morning': 10, 'spatial_offpeak_control': 0, 'temporal_included': 30, 'temporal_valid_roads': 1152, 'scope': 'stratified_sample_not_full_test'}。
- `attention_swap/day`：attention_swap，分母 {'spatial_morning_to_evening': 10, 'spatial_evening_to_morning': 10, 'spatial_offpeak_control': 0, 'temporal_included': 30, 'temporal_valid_roads': 1152, 'scope': 'stratified_sample_not_full_test'}。
- `gradient/30min`：gradient，分母 {'period_windows': 30, 'road_windows': 30, 'class_pairs': 6, 'windows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `gradient/1h`：gradient，分母 {'period_windows': 30, 'road_windows': 30, 'class_pairs': 6, 'windows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `gradient/2h`：gradient，分母 {'period_windows': 30, 'road_windows': 30, 'class_pairs': 6, 'windows': 30, 'scope': 'stratified_sample_not_full_test'}。
- `gradient/day`：gradient，分母 {'period_windows': 30, 'road_windows': 30, 'class_pairs': 6, 'windows': 30, 'scope': 'stratified_sample_not_full_test'}。

## 复核

路径相对本轮目录。

- 任务（CPU2 归档 `tasks/`）
- 样本清单（CPU2 归档 `manifests/`）
- 提交清单（CPU2 归档 `COMMIT_MANIFEST.json`）

抽样指标不是全测试集。训练日全量真值只用于交通关系和分组定义。
可比较频率是同一 split 里交换和对应梯度都存在的频率。少于两个有效梯度配对只说明分母不足，不是显著性判断。

[查找本批原件和旧提交](../../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
