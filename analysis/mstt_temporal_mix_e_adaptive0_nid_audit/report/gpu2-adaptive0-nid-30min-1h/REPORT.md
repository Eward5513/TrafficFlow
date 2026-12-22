# Adaptive0 NID 两频阶段性审计

范围：`two_frequency_provisional`。这不是四频正式分类，文件里也不会出现 `final_four_frequency`。
两频共识只描述 30min 和 1h 这两份独立 checkpoint。四频重算时应当把四个频率重新等权平均，不能把这份两频结果再当作第三个模型。
分类对后续 ST24+PE8 是否有用，要等那次训练，本报告不回答。

## Q1 输入身份与性能

主表征是 `best_checkpoint.pt`，选择规则是验证集流入 MAE。`best_by_loss_checkpoint.pt` 只做敏感性对照。
NID 行顺序同时要求当前图文件彼此一致，以及 checkpoint 的 `graph_sha256` 等于这份图。`run_metadata.json` 里若有 `graph.graph_sha256`，也必须相同。
split 用窗口目录的 `split_manifest.json`，哈希必须等于训练 metadata。评估种子来自配置、checkpoint 和 metadata 里实际写出的字段，彼此一致且为 42–46。对不上的历史参照只让该对照不可用。
- adaptive0_runs: pass。30min=ready, 1h=ready
- training_graph_identity: pass。efeac40434dcfb00241ddd9cdb79614765612f743914dd02070fd72733509d01
- node_order: pass。227e59b1a27d391b61888bcfc4031bfd9d98f3f8d0852707d99dd7ae362eacd5
- adaptive0_width: pass。NID key embedding.node_embedding.weight (1406, 16); adaptive table absent
- consensus_maps: pass。30/30 published
- adaptive0_cluster_shards: pass。60/60 complete

下表是同频、model seed 42 的五种子无权重平均。Adaptive0 宽度是 64，E 是 96，独立 NID 的 FFN 也不同，差值不能单独归因于去掉 Adaptive32。

| 频率 | 划分 | 参照 | 指标 | Adaptive0 | 参照值 | 差值 | 相对差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1h | validation | e | mae | 1.5064 | 1.3859 | 0.1204 | 0.0869 |
| 1h | validation | e | inflow_mae | 2.2328 | 2.1048 | 0.1281 | 0.0608 |
| 1h | validation | e | outflow_mae | 2.2716 | 2.1130 | 0.1586 | 0.0751 |
| 1h | validation | e | accumulation_start_mae | 0.7577 | 0.6608 | 0.0969 | 0.1467 |
| 1h | validation | e | accumulation_end_mae | 0.7634 | 0.6653 | 0.0981 | 0.1475 |
| 1h | validation | nid_ffn96 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 1h | validation | nid_ffn64 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 1h | test | e | mae | 1.6950 | 1.5716 | 0.1234 | 0.0785 |
| 1h | test | e | inflow_mae | 2.5664 | 2.4400 | 0.1264 | 0.0518 |
| 1h | test | e | outflow_mae | 2.6013 | 2.4432 | 0.1582 | 0.0647 |
| 1h | test | e | accumulation_start_mae | 0.8035 | 0.6989 | 0.1046 | 0.1497 |
| 1h | test | e | accumulation_end_mae | 0.8086 | 0.7043 | 0.1044 | 0.1482 |
| 1h | test | nid_ffn96 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 1h | test | nid_ffn64 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 30min | validation | e | mae | 1.4916 | 1.3982 | 0.0934 | 0.0668 |
| 30min | validation | e | inflow_mae | 2.2162 | 2.1165 | 0.0997 | 0.0471 |
| 30min | validation | e | outflow_mae | 2.2494 | 2.1231 | 0.1263 | 0.0595 |
| 30min | validation | e | accumulation_start_mae | 0.7494 | 0.6755 | 0.0739 | 0.1094 |
| 30min | validation | e | accumulation_end_mae | 0.7512 | 0.6777 | 0.0735 | 0.1084 |
| 30min | validation | nid_ffn96 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 30min | validation | nid_ffn64 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 30min | test | e | mae | 1.6645 | 1.5816 | 0.0830 | 0.0525 |
| 30min | test | e | inflow_mae | 2.5203 | 2.4434 | 0.0769 | 0.0315 |
| 30min | test | e | outflow_mae | 2.5526 | 2.4476 | 0.1050 | 0.0429 |
| 30min | test | e | accumulation_start_mae | 0.7925 | 0.7171 | 0.0754 | 0.1051 |
| 30min | test | e | accumulation_end_mae | 0.7928 | 0.7182 | 0.0746 | 0.1038 |
| 30min | test | nid_ffn96 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |
| 30min | test | nid_ffn64 |  |  |  |  | reference_unavailable metrics_comparable is not true for both models |

测试划分的行只描述结果，不参与选择。

- adaptive0 30min: ready，run `20261211T225222_42a57aa9`，epoch 82，checkpoint `dd05f91d8ff66eb3eebb01e8e543705e32af9e4f5b629ec87851ec63052fced6`。
- e 30min: ready，run `20261208T170949_d053eed0_e`，epoch 77，checkpoint `2912fbda1c97585f57379ca644d2f66269ded8492ada18278216f4233df5f681`。
- nid_ffn96 30min: unavailable，run ``，epoch None，checkpoint ``。
- nid_ffn64 30min: unavailable，run ``，epoch None，checkpoint ``。
- adaptive0 1h: ready，run `20261211T225222_4e6e2c79`，epoch 78，checkpoint `f2d6e91939a52b4b61ddf8caae45266854708efbae969371c9177c6d949207c1`。
- e 1h: ready，run `20261208T170949_cb11c8bc_e`，epoch 87，checkpoint `7810cf8de694dac7060f62e506897f7d4a36983edb86373b6593af2c0be20a17`。
- nid_ffn96 1h: unavailable，run ``，epoch None，checkpoint ``。
- nid_ffn64 1h: unavailable，run ``，epoch None，checkpoint ``。

## Q2 空间表征的谱

representation_spectrum.csv 有 6 行。有效秩定义在 spectrum 表的 effective_rank_definition 列：中心化后奇异值能量份额的指数熵。

## Q3 表征相似性

representation_similarity.csv 有 9 行。比较前核对了道路顺序哈希。顺序不同的来源不会逐元素比较。

## Q4–Q5 聚类、K 和稳定性

每个可用 NID 都在原始 16 维上做了 K=2..16。raw 保留模长；row_l2 把非零行除以自身 L2，零范数行留在原点并单独计数，没有做逐维 z-score。
每个候选是 20 次 KMeans（种子 42–61，`n_init=1`，`k-means++`）。代表划分是 inertia 最小的一次，相同 inertia 取较小种子。
两频主流程要发布 2 种预处理 × 15 个 K，共 30 份共识，对应 60 个 Adaptive0 聚类分片。历史参照和 GPU replay 不计入这个分母。缺任何一份，本轮 QC 和退出状态都是未完成，已经写出的候选仍然保留。
本轮发布情况：30/30 published。
PCA 只出现在图里，不参与聚类。参照模型的划分只做同频 ARI/NMI，不进入共识矩阵。

没有唯一推荐：`selected=null`。全部候选地图仍然保留。
规则：Rank Adaptive0 candidates that pass the screens by cross-frequency representative ARI, then mean draw ARI, then lower Davies-Bouldin, then larger minimum class fraction, then smaller K, then raw before row-L2. Screens: every requested frequency has 20 nonempty draws, minimum class fraction at least the configured threshold, and mean draw ARI at least 0.5. Support is cross-frequency ARI >= 0.5 and mean draw ARI >= 0.7. Against is flow-quantile ARI >= 0.5 or cross-frequency ARI < 0.3 or a class below the size threshold. Support together with against is a conflict, and selected stays null. If the best two screened candidates differ in K or preprocess and their cross-frequency ARI differs by less than 0.05, selected stays null. Test labels are not read.
Pareto 候选（交叉频率 ARI、draw ARI、silhouette、最小类比例越高越好，Davies–Bouldin 越低越好）：raw K=2、raw K=4、row_l2 K=2、row_l2 K=4
支持证据：raw K=7；raw K=8；raw K=9；raw K=10；raw K=14；raw K=15；row_l2 K=5；row_l2 K=6；row_l2 K=9；row_l2 K=10
反对或保留证据：raw K=2: train-inflow quantile partition has ARI >= 0.5；raw K=3: train-inflow quantile partition has ARI >= 0.5；raw K=4: train-inflow quantile partition has ARI >= 0.5；raw K=5: train-inflow quantile partition has ARI >= 0.5；raw K=6: train-inflow quantile partition has ARI >= 0.5；raw K=11: a class is below the size screen；raw K=12: a class is below the size screen；raw K=13: a class is below the size screen；raw K=16: a class is below the size screen；row_l2 K=2: train-inflow quantile partition has ARI >= 0.5；row_l2 K=3: train-inflow quantile partition has ARI >= 0.5；row_l2 K=4: train-inflow quantile partition has ARI >= 0.5
过小类阈值只是筛查，不是证明这个 K 无效。完整排序在 `tables/candidate_summary.csv`。

## Q6 训练过程

Q6 的时序覆盖不足：运行目录里没有逐 epoch 的 NID 表，只有流入选择和损失选择这两份 checkpoint。两者的差异在相似性表里，不能当成训练曲线。

## Q7 交通语义和重建难度

训练集画像只使用两份 Adaptive0 已核验且彼此相同的 train 日期，每个目标文件只计一次。日历只提供这些日期的 `arranged_rest`，不用日历自己的 train 清单，也不从验证或测试补日期。
类均值曲线先取该日型、该通道的 `[288, 1406]`，再取类内道路，得到 `[288]`。峰时、峰谷差和早晚峰都按这个 slot 轴。
`tables/class_diurnal_curves.csv` 的 `raw_mean` 是原尺度类均值，`scale_free_mean` 是这条类均值曲线除以它自己的日内均值。这是流量规模被拿掉之后的类平均形状。
`shape_dispersion_work_inflow` 是另一件事：每条路先除以自己的日内均值，再在每个 slot 上计算道路之间的标准差，最后对 slot 取平均。零均值的路不进入这个离散度。它回答类内形状是否整齐，不回答类之间谁的流量更大。
训练流入等频分位在 `tables/flow_quantile_reference.csv` 和同一张日内曲线表里。ARI 高只说明学到的类和按流量分组很像，不是因果。
CV 用总体标准差除以均值；均值为 0 时 CV 记为空。
图是有向的：`adjacency[u, v] = 1` 表示从 u 到 v。同/跨类比例只统计出边。`r_nodes.speed` 是静态速度属性，不是观测速度；观测速度这次没有可用的全量通道。
核验训练日 ['2023_04_01', '2023_04_02', '2023_04_03', '2023_04_04', '2023_04_05', '2023_04_06', '2023_04_07', '2023_04_08', '2023_04_10', '2023_04_11', '2023_04_12', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_16', '2023_04_17', '2023_04_18', '2023_04_19', '2023_04_20', '2023_04_21']，实际使用 ['2023_04_01', '2023_04_02', '2023_04_03', '2023_04_04', '2023_04_05', '2023_04_06', '2023_04_07', '2023_04_08', '2023_04_10', '2023_04_11', '2023_04_12', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_16', '2023_04_17', '2023_04_18', '2023_04_19', '2023_04_20', '2023_04_21']，缺失 []，工作日 14，休息日 6。
类别画像在 `class_traffic_profiles.csv`，行里有类大小、分位数、实际工作日/休息日天数和类内形状离散，不只是均值。
同 K 的训练流入等频分位是固定规则参照。它和学到的分类的 ARI 高，只说明两者很像按流量分组，不是因果，也不保证下游有效。
验证误差在 `tables/class_error_profiles.csv`：每个 seed 先按道路和状态累加绝对误差、有符号误差、低估/高估和分母，再按类汇总。pooled 行只在 42–46 全部可用时把这些和加起来再相除。全网口径在 `tables/class_error_network.csv`，不写进类别行。
同频 E 的配对在 `tables/class_error_pairs.csv`。两边都要有验证归档，道路顺序一致，并用 `sample_index`、split 日期、`window_start_slot`、`target_slot` 对齐；日期来自验证 split 的日期顺序，不用 weekday 当唯一日期。对齐后的真值不一致就舍弃该 seed。没有用测试集补齐。

## Q8–Q10 逐道路标签、共识和交付

每个 K 和每种预处理单独累加共归属：频率内部对全部 draw 等权，然后频率之间等权。不同 K 的矩阵没有混合。
距离是 `1-S` 的 average-linkage，切成正好 K 类，再按类内最小 node_index 重编号。
每条道路都有一个确定的 `class_id`。没有未分类、软路由，也不会按样本重新随机分类。
在后续训练里，这个 `class_id` 是道路的静态属性：同一个 node 在所有 batch、时间和渗透率上用同一个类。
以后的时间 ID 仍是 E 的 `24*day_type+hour`。这一轮没有实现类别和时刻的交互参数。
稳定性是经验一致率，不是校准概率。单例的类内共归属和 margin 是空值。
`representative_frequencies_agree` 表示各频率代表划分在 Hungarian 对齐后的标签彼此相同，即使这个共同标签不是共识类。`representatives_match_consensus` 才表示每个频率的代表标签都等于共识类。
已发布候选地图 30 份，索引覆盖 0..1405，类编号是连续的 0..K-1。
机器可读推荐是 `selected=null`。
已发布地图的不稳定或边界道路数（按各自清单）最小 0，最大 267。
GPU3 完成后可以用同一入口把频率改成 `30min,1h,2h,day` 并换一个新的 audit id 重算四频共识。

## GPU 干预

这次没有运行 GPU replay。共识标签不依赖它。窗口若运行，会按 seed、split 日期、day_type 和时段冻结，随机对照的均值只包含标记为可比的抽取。

## 阻塞与限制

# 阻塞

没有阻塞项。

## 不可判定的参照

- nid_ffn96 30min: phase=absent: run directory is absent
- nid_ffn64 30min: no complete 100-epoch run in the scheduler record or on the result roots
- nid_ffn96 1h: phase=absent: run directory is absent
- nid_ffn64 1h: no complete 100-epoch run in the scheduler record or on the result roots

测试集指标只在 Q1 里描述，没有用来选 K、做预处理、选 checkpoint、挑干预窗口或改任何超参数。

[查找本批原件和旧提交](../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
