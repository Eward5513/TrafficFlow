# MSTT 单轴身份预训练

时间轴和道路轴分开训练。每个模型只有一张 16 维身份表，主干是 Value32 拼接后的 48 维单层 TSF。
聚类只使用这张表的原始向量。验证集上的替换误差不参与选 K，测试集不参与选 K、选代表或选 checkpoint。

## 重建结果

| 频率 | 轴 | 测试 inflow MAE | K | silhouette | 类内 ARI | 类大小 | 置乱 ΔMAE | 代表 ΔMAE |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 30min | 时间 | 3.0662 | 2 | 0.2735 | 0.9992 | 986–1030 | 0.8432 | 0.2867 |
| 30min | 道路 |  |  |  |  |  |  |  |
| 1h | 时间 | 2.9806 | 2 | 0.1985 | 0.9984 | 994–1022 | 0.8971 | 0.2612 |
| 1h | 道路 |  |  |  |  |  |  |  |
| 2h | 时间 | 2.9269 | 2 | 0.1751 | 0.9866 | 935–1081 | 0.9596 | 0.6585 |
| 2h | 道路 |  |  |  |  |  |  |  |
| day | 时间 | 3.0362 | 2 | 0.1869 | 0.9952 | 985–1031 | 0.9008 | 0.4152 |
| day | 道路 |  |  |  |  |  |  |  |

## 和历史 Adaptive32 的整体参照

| 频率 | 时间 | 道路 | D | 时间−道路 | 时间−D | 道路−D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30min | 3.0662 |  | 2.4520 |  | 0.6142 |  |
| 1h | 2.9806 |  | 2.4435 |  | 0.5371 |  |
| 2h | 2.9269 |  | 2.4170 |  | 0.5099 |  |
| day | 3.0362 |  | 2.4452 |  | 0.5910 |  |

D 的主干宽度和身份通道都与这次的单轴模型不同，差值只说明整体重建水平。

## 没有完成的运行

四组道路训练都在第 0 个 epoch 结束时退出，退出码 1。道路表的查表计数是 1406 行，预先写入的 `history_hits` 仍是 2016 个 week slot，epoch 对账无法广播。首个 batch 的损失有限，1406 行全部命中。没有被接受的完整 checkpoint，聚类和冻结替换因此没有启动。上表里的空单元格是这四次失败，不是还在排队。

## 类别在说什么

### 30min 时间

规则选出的 K=2。selected by mean silhouette, then mean ARI, then smaller K

- 类 0，1030 个成员。周末槽比例 0.3243，早高峰比例 0.1505，晚高峰比例 0.1039，全网流入相对水平 1.3992。代表是周内槽 1956。
- 类 1，986 个成员。周末槽比例 0.2454，早高峰比例 0.0132，晚高峰比例 0.0619，全网流入相对水平 0.5477，对应的全网流入低于平均。代表是周内槽 2007。

中心化后的有效秩：训练表 6.08，初始化 15.93。
相邻 5 分钟片的平均距离是 0.1519，打乱周内槽后是 0.2892。

### 30min 道路

训练失败（train exit produced no completed run），没有冻结的聚类结果。

### 1h 时间

规则选出的 K=2。selected by mean silhouette, then mean ARI, then smaller K

- 类 0，1022 个成员。周末槽比例 0.3131，早高峰比例 0.1487，晚高峰比例 0.1174，全网流入相对水平 1.4460。代表是周内槽 981。
- 类 1，994 个成员。周末槽比例 0.2575，早高峰比例 0.0161，晚高峰比例 0.0483，全网流入相对水平 0.5050，对应的全网流入低于平均。代表是周内槽 1206。

中心化后的有效秩：训练表 10.11，初始化 15.93。
相邻 5 分钟片的平均距离是 0.4005，打乱周内槽后是 0.5555。

### 1h 道路

训练失败（train exit produced no completed run），没有冻结的聚类结果。

### 2h 时间

规则选出的 K=2。selected by mean silhouette, then mean ARI, then smaller K

- 类 0，935 个成员。周末槽比例 0.2620，早高峰比例 0.0182，晚高峰比例 0.0439，全网流入相对水平 0.4717，对应的全网流入低于平均。代表是周内槽 916。
- 类 1，1081 个成员。周末槽比例 0.3062，早高峰比例 0.1397，晚高峰比例 0.1175，全网流入相对水平 1.4228。代表是周内槽 1564。

中心化后的有效秩：训练表 11.03，初始化 15.93。
相邻 5 分钟片的平均距离是 0.4161，打乱周内槽后是 0.5492。

### 2h 道路

训练失败（train exit produced no completed run），没有冻结的聚类结果。

### day 时间

规则选出的 K=2。selected by mean silhouette, then mean ARI, then smaller K

- 类 0，985 个成员。周末槽比例 0.2711，早高峰比例 0.0020，晚高峰比例 0.0406，全网流入相对水平 0.4903，对应的全网流入低于平均。代表是周内槽 1486。
- 类 1，1031 个成员。周末槽比例 0.2997，早高峰比例 0.1610，晚高峰比例 0.1242，全网流入相对水平 1.4489。代表是周内槽 1958。

中心化后的有效秩：训练表 10.83，初始化 15.93。
相邻 5 分钟片的平均距离是 0.3938，打乱周内槽后是 0.5244。

### day 道路

训练失败（train exit produced no completed run），没有冻结的聚类结果。

## 不同频率的类别是否对齐

比较的是同一 week_slot 或同一 edge_id 上的类别分配，用 ARI，不比较类编号，也不比较两套 16 维坐标。

- week 30min 对 1h：ARI 0.5563
- week 30min 对 2h：ARI 0.5257
- week 30min 对 day：ARI 0.5431
- week 1h 对 2h：ARI 0.5940
- week 1h 对 day：ARI 0.5638
- week 2h 对 day：ARI 0.5300

## 三个问题

模型是否使用身份：验证集上把身份行打乱后，inflow MAE 的变化（干预减原表）为 week 30min 0.8432，week 1h 0.8971，week 2h 0.9596，week day 0.9008。变化接近零说明这次置乱几乎不损害重建；变化明显为正说明模型用到了原来的身份行。
时间类和道路类分别对应什么：上表按训练日真值描述了周末/高峰占比、流量水平和归一化日内形状。流量规模与曲线形状分开列出；道路类里均值为零的成员不参与形状平均。
每类一个真实成员能否保住重建：代表替换的验证 inflow MAE 变化为 week 30min 0.2867，week 1h 0.2612，week 2h 0.6585，week day 0.4152。这个数小，说明该类用一个固定向量仍接近原表；这个数大，说明压缩掉了重建所依赖的差异。随机分组的同尺寸压缩在汇总表的 random_group 列，用来对照类结构本身是否有用。
置乱变化的范围是 0.8432 到 0.9596；代表替换的范围是 0.2612 到 0.6585。

## 产物

- 调度状态：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/state.json`
- 汇总表：`/home/tzhang174/TrafficFlow/analysis/mstt_id_pretrain/summary.csv`
- week 30min 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_week16_value32_tsf48/seed_42/20261205T021805_9dc0e1c5`
- week 30min 映射：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/30min/assignments.csv`
- week 30min 代表：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/30min/representatives.npy`
- road 30min 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_road16_value32_tsf48/seed_42/20261205T032815_7c857163`
- week 1h 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_1h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_week16_value32_tsf48/seed_42/20261205T021805_18805af1`
- week 1h 映射：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/1h/assignments.csv`
- week 1h 代表：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/1h/representatives.npy`
- road 1h 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_1h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_road16_value32_tsf48/seed_42/20261205T032857_19c01824`
- week 2h 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_2h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_week16_value32_tsf48/seed_42/20261205T021805_4dc0e8c8`
- week 2h 映射：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/2h/assignments.csv`
- week 2h 代表：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/2h/representatives.npy`
- road 2h 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_2h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_road16_value32_tsf48/seed_42/20261205T033407_8803e613`
- week day 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_day_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_week16_value32_tsf48/seed_42/20261205T021805_6673e83e`
- week day 映射：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/day/assignments.csv`
- week day 代表：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_id_pretrain/clusters/week/day/representatives.npy`
- road day 训练目录：`/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_day_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_road16_value32_tsf48/seed_42/20261205T055427_0a3d45a4`
