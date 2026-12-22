# GPU4 自动学习样本分配

## 实际路由的测试集结果

### 30min

|组别|inflow MAE 均值 ± 采样标准差|任务损失|主 epoch（从 1 开始）|
|---|---:|---:|---:|
|A shared152|2.493930 ± 0.009993|2.439808|49|
|B ffn_random|2.477927 ± 0.014859|2.426652|45|
|C ffn_competition|2.654528 ± 0.013899|2.542038|61|
|D head_random|2.505312 ± 0.012849|2.435295|49|
|E head_competition|2.711774 ± 0.021637|2.604558|37|
|Base_TimeE Base_TimeE|2.443383 ± 0.006145|2.372761|78|

|实际路由配对|inflow MAE 差|相对差|
|---|---:|---:|
|C ffn_competition − B ffn_random|+0.176601|+7.13%|
|C ffn_competition − A shared152|+0.160598|+6.44%|
|C ffn_competition − Base_TimeE Base_TimeE|+0.211145|+8.64%|
|E head_competition − D head_random|+0.206462|+8.24%|
|E head_competition − Base_TimeE Base_TimeE|+0.268391|+10.98%|
|A shared152 − Base_TimeE Base_TimeE|+0.050547|+2.07%|

C ffn_competition 与 B ffn_random 比较，没有观察到超过固定随机分配的额外收益。

E head_competition 与 D head_random 比较，没有观察到超过固定随机分配的额外收益。

### 1h

|组别|inflow MAE 均值 ± 采样标准差|任务损失|主 epoch（从 1 开始）|
|---|---:|---:|---:|
|A shared152|2.503439 ± 0.008138|2.437398|88|
|B ffn_random|2.551162 ± 0.006533|2.507176|30|
|C ffn_competition|2.681464 ± 0.010506|2.576288|45|
|D head_random|2.451354 ± 0.014386|2.365863|81|
|E head_competition|2.740124 ± 0.011310|2.584834|70|
|Base_TimeE Base_TimeE|2.439955 ± 0.010518|2.357858|88|

|实际路由配对|inflow MAE 差|相对差|
|---|---:|---:|
|C ffn_competition − B ffn_random|+0.130302|+5.11%|
|C ffn_competition − A shared152|+0.178025|+7.11%|
|C ffn_competition − Base_TimeE Base_TimeE|+0.241509|+9.90%|
|E head_competition − D head_random|+0.288769|+11.78%|
|E head_competition − Base_TimeE Base_TimeE|+0.300168|+12.30%|
|A shared152 − Base_TimeE Base_TimeE|+0.063484|+2.60%|

C ffn_competition 与 B ffn_random 比较，没有观察到超过固定随机分配的额外收益。

E head_competition 与 D head_random 比较，没有观察到超过固定随机分配的额外收益。

### 2h

|组别|inflow MAE 均值 ± 采样标准差|任务损失|主 epoch（从 1 开始）|
|---|---:|---:|---:|
|A shared152|2.444982 ± 0.007461|2.378019|89|
|B ffn_random|2.575458 ± 0.004812|2.467413|96|
|C ffn_competition|2.608520 ± 0.009719|2.541929|26|
|D head_random|2.425470 ± 0.004500|2.349231|92|
|E head_competition|2.647530 ± 0.008867|2.510745|72|
|Base_TimeE Base_TimeE|2.409414 ± 0.006479|2.334959|82|

|实际路由配对|inflow MAE 差|相对差|
|---|---:|---:|
|C ffn_competition − B ffn_random|+0.033062|+1.28%|
|C ffn_competition − A shared152|+0.163538|+6.69%|
|C ffn_competition − Base_TimeE Base_TimeE|+0.199107|+8.26%|
|E head_competition − D head_random|+0.222060|+9.16%|
|E head_competition − Base_TimeE Base_TimeE|+0.238116|+9.88%|
|A shared152 − Base_TimeE Base_TimeE|+0.035569|+1.48%|

C ffn_competition 与 B ffn_random 比较，没有观察到超过固定随机分配的额外收益。

E head_competition 与 D head_random 比较，没有观察到超过固定随机分配的额外收益。

### day

|组别|inflow MAE 均值 ± 采样标准差|任务损失|主 epoch（从 1 开始）|
|---|---:|---:|---:|
|A shared152|2.377832 ± 0.004184|2.317649|90|
|B ffn_random|2.437580 ± 0.005708|2.418743|23|
|C ffn_competition|2.542656 ± 0.001078|2.511317|21|
|D head_random|2.348483 ± 0.006154|2.284849|79|
|E head_competition|2.568252 ± 0.006401|2.521111|22|
|Base_TimeE Base_TimeE|2.354815 ± 0.007095|2.287782|88|

|实际路由配对|inflow MAE 差|相对差|
|---|---:|---:|
|C ffn_competition − B ffn_random|+0.105075|+4.31%|
|C ffn_competition − A shared152|+0.164824|+6.93%|
|C ffn_competition − Base_TimeE Base_TimeE|+0.187841|+7.98%|
|E head_competition − D head_random|+0.219769|+9.36%|
|E head_competition − Base_TimeE Base_TimeE|+0.213437|+9.06%|
|A shared152 − Base_TimeE Base_TimeE|+0.023017|+0.98%|

C ffn_competition 与 B ffn_random 比较，没有观察到超过固定随机分配的额外收益。

E head_competition 与 D head_random 比较，没有观察到超过固定随机分配的额外收益。

## 路由机制和稳定性

- 30min B ffn_random 的任务后悔值为 0.014648，置换后任务损失变化 +0.000052，赢家一致率 50.00%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- 1h B ffn_random 的任务后悔值为 0.012440，置换后任务损失变化 -0.000050，赢家一致率 50.02%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- 2h B ffn_random 的任务后悔值为 0.021900，置换后任务损失变化 -0.000008，赢家一致率 50.03%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- day B ffn_random 的任务后悔值为 0.015784，置换后任务损失变化 -0.000014，赢家一致率 50.03%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- 30min C ffn_competition 的任务后悔值为 0.826057，置换后任务损失变化 -0.005506，赢家一致率 72.18%，五种采样全部同路由 98.64%。连续十轮低于 1% 的标记为 validation_route_0_share_collapse。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- 1h C ffn_competition 的任务后悔值为 0.870301，置换后任务损失变化 -0.018382，赢家一致率 69.38%，五种采样全部同路由 99.33%。连续十轮低于 1% 的标记为 route_0_share_collapse, validation_route_0_share_collapse。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- 2h C ffn_competition 的任务后悔值为 0.772508，置换后任务损失变化 -0.003747，赢家一致率 74.63%，五种采样全部同路由 99.75%。连续十轮低于 1% 的标记为 validation_route_1_share_collapse。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- day C ffn_competition 的任务后悔值为 0.748306，置换后任务损失变化 -0.034924，赢家一致率 50.03%，五种采样全部同路由 98.75%。连续十轮低于 1% 的标记为 无。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- 30min D head_random 的任务后悔值为 0.024886，置换后任务损失变化 +0.000011，赢家一致率 49.96%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- 1h D head_random 的任务后悔值为 0.020706，置换后任务损失变化 +0.000021，赢家一致率 49.99%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- 2h D head_random 的任务后悔值为 0.015066，置换后任务损失变化 +0.000013，赢家一致率 50.01%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- day D head_random 的任务后悔值为 0.020417，置换后任务损失变化 -0.000002，赢家一致率 50.00%，五种采样全部同路由 100.00%。连续十轮低于 1% 的标记为 无。
- 30min E head_competition 的任务后悔值为 0.870274，置换后任务损失变化 -0.004077，赢家一致率 69.47%，五种采样全部同路由 96.74%。连续十轮低于 1% 的标记为 validation_route_0_share_collapse。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- 1h E head_competition 的任务后悔值为 0.942751，置换后任务损失变化 -0.015198，赢家一致率 68.43%，五种采样全部同路由 96.03%。连续十轮低于 1% 的标记为 validation_route_0_share_collapse。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- 2h E head_competition 的任务后悔值为 0.866841，置换后任务损失变化 -0.007896，赢家一致率 70.90%，五种采样全部同路由 96.88%。连续十轮低于 1% 的标记为 无。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。
- day E head_competition 的任务后悔值为 0.791434，置换后任务损失变化 -0.006425，赢家一致率 68.84%，五种采样全部同路由 97.05%。连续十轮低于 1% 的标记为 无。
  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。

## 统计口径与限制

各频率独立比较。每个采样种子按全部道路窗口等权，再对五个种子等权。标准差使用 ddof=1。模型种子只有 42，不能从观测变化推断初始化方差或显著性。绝对和相对差按日期与采样种子另列，分母是右侧对照。
A shared152 与 C ffn_competition 只匹配所选宽度。D head_random 和 E head_competition 都增加一个线性头。所有专家模型训练及推理均密集计算两个候选，共用一次 T/S，无稀疏加速。
oracle_task 只给任务损失下界，oracle_inflow 只给流入 MAE 下界。两者均事后使用标签，不能证明分配可学。同时好指两个损失均不超过训练面板候选损失中位数，同时差指两者均超过。负预测率仅作描述。
在线统计混合不同批次权重。专家预热时每个样本同时计入两支。梯度记录裁剪前范数，AdamW 位移还包含动量和衰减。路由 CE 与主干共同裁剪。功能面板每个 split 最多 8 个训练采样种子 42 的窗口，空类支持不足，梯度比较不作因果推断。
跨模型编号用验证集确定一次整体对调。详细分箱边界和支持数在各任务 audit.json，分日类型道路时隙计数在 stability 分片。
运行开销见 resources.csv，队列等待和时限估算见 manifest.json。写盘耗时为应用侧等待，不能折算物理网络流量。损失最优权重的独立评估见各正式目录 checkpoint_comparison.json。缺口见 BLOCKERS.md。

原 QC 记录完成 24 项，结果检查通过。清单的 5,710 项中只有 18 项随清单提交，余下 5,692 项不在该 Git 快照内。

[查找本批原件和旧提交](../../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
