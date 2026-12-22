# GPU1 共享 Base SwiGLU FFN 功能分化审计

这是已训练共享 Base（`tod_jointhour`，不是三专家 E）的事后审计。
五个采样 seed 是同一训练种子下的观测，不是五次独立训练。
审计状态：`complete`。

负的损失变化表示该操作降低了损失。缺失数值保持空白，不补 0。
抽样探针的 MAE 不是全量测试集 MAE。

## Q1–Q8

### Q1/Q2 类内是否比类间更稳定

| 频率 | 分组 | 目标 | 范围 | 子集 | 有效日期 | 同向日期 | 效应 | 反例 | 判定 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| 30min | manual |  | activation | discovery | 12 |  | 0.04280073941 | 0.007224930091 | supports_partial |
| 30min | manual |  | activation | holdout | 8 |  | 0.03557417609 | 0.01060448191 | supports_partial |
| 30min | manual |  | activation | validation | 4 |  | 0.07928626291 | 0.002796854089 | supports_partial |
| 30min | manual |  | activation | test | 5 |  | 0.03237048315 | 0.02306062124 | supports_partial |
| 30min | learned_k4 |  | activation | discovery | 12 |  | 0.06679824748 | 0.007224930091 | supports_partial |
| 30min | learned_k4 |  | activation | holdout | 8 |  | 0.05749310752 | 0.01060448191 | supports_partial |
| 30min | learned_k4 |  | activation | validation | 4 |  | 0.1150295524 | 0.002796854089 | supports_partial |
| 30min | learned_k4 |  | activation | test | 5 |  | 0.04441778185 | 0.02306062124 | supports_partial |
| 30min | replay_stratum |  | activation | discovery | 12 |  | 0.06904930366 | 0.007224930091 | supports_partial |
| 30min | replay_stratum |  | activation | holdout | 8 |  | 0.05335333986 | 0.01060448191 | supports_partial |
| 30min | replay_stratum |  | activation | validation | 4 |  | 0.1215412228 | 0.002796854089 | supports_partial |
| 30min | replay_stratum |  | activation | test | 5 |  | 0.05282216369 | 0.02306062124 | supports_partial |
| 1h | manual |  | activation | discovery | 12 |  | 0.05076031192 | 0.01980708672 | supports_partial |
| 1h | manual |  | activation | holdout | 8 |  | 0.04199635003 | 0.004430937397 | supports_partial |
| 1h | manual |  | activation | validation | 4 |  | 0.0903651347 | 0.05817257753 | supports_partial |
| 1h | manual |  | activation | test | 5 |  | 0.03613097157 | 0.01831741392 | supports_partial |
| 1h | learned_k4 |  | activation | discovery | 12 |  | 0.06057464622 | 0.01980708672 | supports_partial |
| 1h | learned_k4 |  | activation | holdout | 8 |  | 0.04670881582 | 0.004430937397 | supports_partial |
| 1h | learned_k4 |  | activation | validation | 4 |  | 0.1367373263 | 0.05817257753 | supports_partial |
| 1h | learned_k4 |  | activation | test | 5 |  | 0.05507852519 | 0.01831741392 | supports_partial |
| 1h | replay_stratum |  | activation | discovery | 12 |  | 0.08327508033 | 0.01980708672 | supports_partial |
| 1h | replay_stratum |  | activation | holdout | 8 |  | 0.06273294206 | 0.004430937397 | supports_partial |
| 1h | replay_stratum |  | activation | validation | 4 |  | 0.140124163 | 0.05817257753 | supports_partial |
| 1h | replay_stratum |  | activation | test | 5 |  | 0.06155116414 | 0.01831741392 | supports_partial |
| 2h | manual |  | activation | discovery | 12 |  | 0.06054333877 | 0.01621533905 | supports_partial |
| 2h | manual |  | activation | holdout | 8 |  | 0.05101870268 | 0.01181637528 | supports_partial |
| 2h | manual |  | activation | validation | 4 |  | 0.1067112428 | 0.03537599395 | supports_partial |
| 2h | manual |  | activation | test | 5 |  | 0.04637354832 | 0.01557561875 | supports_partial |
| 2h | learned_k4 |  | activation | discovery | 12 |  | 0.08656333584 | 0.01621533905 | supports_partial |
| 2h | learned_k4 |  | activation | holdout | 8 |  | 0.0792309252 | 0.01181637528 | supports_partial |
| 2h | learned_k4 |  | activation | validation | 4 |  | 0.1335594243 | 0.03537599395 | supports_partial |
| 2h | learned_k4 |  | activation | test | 5 |  | 0.04803128114 | 0.01557561875 | supports_partial |
| 2h | replay_stratum |  | activation | discovery | 12 |  | 0.09527498926 | 0.01621533905 | supports_partial |
| 2h | replay_stratum |  | activation | holdout | 8 |  | 0.07486946394 | 0.01181637528 | supports_partial |
| 2h | replay_stratum |  | activation | validation | 4 |  | 0.1496842627 | 0.03537599395 | supports_partial |
| 2h | replay_stratum |  | activation | test | 5 |  | 0.07160735883 | 0.01557561875 | supports_partial |
| day | manual |  | activation | discovery | 12 |  | 0.05200111807 | 0.006837194675 | supports_partial |
| day | manual |  | activation | holdout | 8 |  | 0.04294986864 | 0.008306185217 | supports_partial |
| day | manual |  | activation | validation | 4 |  | 0.09093755372 | 0.03080725466 | supports_partial |
| day | manual |  | activation | test | 5 |  | 0.03920876515 | 0.00283347336 | supports_partial |
| day | learned_k4 |  | activation | discovery | 12 |  | 0.06988642318 | 0.006837194675 | supports_partial |
| day | learned_k4 |  | activation | holdout | 8 |  | 0.06320962422 | 0.008306185217 | supports_partial |
| day | learned_k4 |  | activation | validation | 4 |  | 0.1186001362 | 0.03080725466 | supports_partial |
| day | learned_k4 |  | activation | test | 5 |  | 0.05733191506 | 0.00283347336 | supports_partial |
| day | replay_stratum |  | activation | discovery | 12 |  | 0.08539329449 | 0.006837194675 | supports_partial |
| day | replay_stratum |  | activation | holdout | 8 |  | 0.06629110639 | 0.008306185217 | supports_partial |
| day | replay_stratum |  | activation | validation | 4 |  | 0.1352037306 | 0.03080725466 | supports_partial |
| day | replay_stratum |  | activation | test | 5 |  | 0.06633931834 | 0.00283347336 | supports_partial |

within-minus-between exceeds all three random-label gaps on the same dates. Primary rows use sample_basis=common: one date/seed set, recomputed for manual, K4, replay stratum, and random_101/102/103. date_ids=2023_04_01;2023_04_03;2023_04_04;2023_04_05;2023_04_08;2023_04_10;2023_04_11;2023_04_12;2023_04_16;2023_04_17;2023_04_18;2023_04_19. Own-basis, road, and supplemental rows stay in the separation table.

### Q3/Q6 是否存在类别特异通道依赖

| 频率 | 分组 | 目标 | 范围 | 子集 | 有效日期 | 同向日期 | 效应 | 反例 | 判定 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| 30min | manual | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 7 | 0.875 | 0 | supports_partial |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 8 | 1.0 | 0 | supports_partial |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 4 | 0.5 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:joint | holdout | 8 | 4 | 0.5 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 2 | 0.5 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:joint | validation | 4 | 2 | 0.5 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 1 | 0.2 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 3 | 0.6 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 1 | 0.2 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_top:joint | test | 5 | 1 | 0.2 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 5 | 0.625 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 7 | 0.875 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 4 | 0.5 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:joint | holdout | 8 | 4 | 0.5 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top:joint | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 3 | 0.6 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 3 | 0.6 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 2 | 0.4 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top:joint | test | 5 | 1 | 0.2 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | holdout | 3 | 3 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | holdout | 3 | 3 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | holdout | 3 | 2 | 0.6666666666666666 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | validation | 1 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | validation | 1 | 1 | 1.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | validation | 1 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | test | 2 | 1 | 0.5 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | test | 2 | 2 | 1.0 | 0 | supports_partial |
| 30min | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | test | 2 | 1 | 0.5 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 8 | 1.0 | 0 | supports_partial |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 6 | 0.75 | 0 | supports_partial |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 1 | 0.125 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:joint | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:joint | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 3 | 0.6 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 4 | 0.8 | 0 | supports_partial |
| 1h | manual | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_top:joint | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 5 | 0.625 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 5 | 0.625 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 1 | 0.125 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:joint | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 1 | 0.25 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:joint | validation | 4 | 1 | 0.25 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 3 | 0.6 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 4 | 0.8 | 0 | supports_partial |
| 1h | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top:joint | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | holdout | 5 | 3 | 0.6 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | holdout | 5 | 5 | 1.0 | 0 | supports_partial |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | holdout | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | validation | 2 | 0 | 0.0 | 1 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | validation | 2 | 1 | 0.5 | 1 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | validation | 2 | 0 | 0.0 | 1 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | test | 1 | 1 | 1.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | test | 1 | 1 | 1.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | test | 1 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 6 | 0.75 | 0 | supports_partial |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 7 | 0.875 | 0 | supports_partial |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 3 | 0.375 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:joint | holdout | 8 | 3 | 0.375 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 3 | 0.75 | 0 | supports_partial |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:joint | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 1 | 0.2 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 5 | 1.0 | 0 | supports_partial |
| 2h | manual | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 1 | 0.2 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_top:joint | test | 5 | 1 | 0.2 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 6 | 0.75 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 6 | 0.75 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 4 | 0.5 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top:joint | holdout | 8 | 3 | 0.375 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 3 | 0.75 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top:joint | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 4 | 0.8 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 4 | 0.8 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 2 | 0.4 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top:joint | test | 5 | 1 | 0.2 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | holdout | 3 | 3 | 1.0 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | holdout | 3 | 2 | 0.6666666666666666 | 0 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | holdout | 3 | 3 | 1.0 | 0 | supports_partial |
| day | manual | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 2 | 0.25 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 1 | 0.125 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 1 | 0.125 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:joint | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| day | manual | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 3 | 0.75 | 0 | supports_partial |
| day | manual | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 3 | 0.75 | 0 | supports_partial |
| day | manual | projected_inflow_mae | selective_top:joint | validation | 4 | 2 | 0.5 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 1 | 0.2 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 3 | 0.6 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_top:joint | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | holdout | 8 | 7 | 0.875 | 0 | supports_partial |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | holdout | 8 | 2 | 0.25 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | holdout | 8 | 3 | 0.375 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:joint | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | validation | 4 | 4 | 1.0 | 0 | supports_partial |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | validation | 4 | 3 | 0.75 | 0 | supports_partial |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | validation | 4 | 1 | 0.25 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:joint | validation | 4 | 1 | 0.25 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_foreign | test | 5 | 2 | 0.4 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_matched_random | test | 5 | 3 | 0.6 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:own_minus_global_top | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top:joint | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_foreign | holdout | 1 | 0 | 0.0 | 1 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_matched_random | holdout | 1 | 0 | 0.0 | 1 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_top_supplemental:own_minus_global_top | holdout | 1 | 0 | 0.0 | 1 | insufficient |

windows=24 of 24; unavailable=none. Windows are equally weighted within a calendar date. The random mean uses draws 101, 102 and 103.

### Q4 类间梯度是否比类内更冲突

| 频率 | 分组 | 目标 | 范围 | 子集 | 有效日期 | 同向日期 | 效应 | 反例 | 判定 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| 30min | manual | training_objective | ffn | discovery | 12 | 0 | 0.009603750000000022 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_gate | discovery | 12 | 0 | 0.049573060700000005 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_value | discovery | 12 | 0 | 0.004359006800000009 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_out | discovery | 12 | 0 | 0.09951961800000003 | 8 | alignment_gap |
| 30min | manual | training_objective | ffn | holdout | 8 | 0 | 0.009309570099999998 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_gate | holdout | 8 | 0 | 0.03229784940000002 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_value | holdout | 8 | 0 | 0.0049871915999999405 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_out | holdout | 8 | 0 | 0.1395860438 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn | validation | 4 | 0 | 0.041680626799999954 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_gate | validation | 4 | 0 | 0.13339446750000006 | 2 | alignment_gap |
| 30min | manual | training_objective | ffn_value | validation | 4 | 0 | 0.017171689400000023 | 0 | alignment_gap |
| 30min | manual | training_objective | ffn_out | validation | 4 | 2 | 0.07240865403 | 18 | alignment_gap |
| 30min | manual | training_objective | ffn | test | 5 | 0 | -0.0035821466000000024 | 0 | opposes |
| 30min | manual | training_objective | ffn_gate | test | 5 | 0 | -0.00798222549999994 | 8 | opposes |
| 30min | manual | training_objective | ffn_value | test | 5 | 0 | -0.0013620469999999774 | 0 | opposes |
| 30min | manual | training_objective | ffn_out | test | 5 | 0 | -0.02824915065 | 25 | opposes |
| 30min | manual | projected_inflow_mae | ffn | discovery | 12 | 0 | 0.0034587647999999582 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_gate | discovery | 12 | 0 | 0.013044567099999904 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_value | discovery | 12 | 0 | 0.0017913312999999764 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_out | discovery | 12 | 0 | 0.11596695010000002 | 36 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0035398571999999406 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_gate | holdout | 8 | 0 | 0.00589892329999997 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_value | holdout | 8 | 0 | 0.0024006447000000097 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_out | holdout | 8 | 0 | 0.1335828462 | 8 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn | validation | 4 | 0 | 0.03363616349999998 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_gate | validation | 4 | 0 | 0.10678473500000008 | 2 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_value | validation | 4 | 0 | 0.0138574320999999 | 0 | alignment_gap |
| 30min | manual | projected_inflow_mae | ffn_out | validation | 4 | 2 | 0.09634035590199999 | 17 | insufficient |
| 30min | manual | projected_inflow_mae | ffn | test | 5 | 0 | -0.007864619300000042 | 0 | opposes |
| 30min | manual | projected_inflow_mae | ffn_gate | test | 5 | 0 | -0.03733206960000002 | 7 | opposes |
| 30min | manual | projected_inflow_mae | ffn_value | test | 5 | 0 | -0.002104340799999993 | 0 | opposes |
| 30min | manual | projected_inflow_mae | ffn_out | test | 5 | 0 | -0.023087290490000002 | 27 | opposes |
| 30min | learned_k4 | training_objective | ffn | discovery | 12 | 0 | 0.02989378669999998 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_gate | discovery | 12 | 0 | 0.16187088519999993 | 1 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_value | discovery | 12 | 0 | 0.012141632700000016 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_out | discovery | 12 | 0 | 0.1379292286 | 7 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.018104388599999965 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_gate | holdout | 8 | 0 | 0.08698133090000004 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_value | holdout | 8 | 0 | 0.007667380299999915 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_out | holdout | 8 | 0 | 0.11128347400000005 | 3 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn | validation | 4 | 0 | 0.08893050940000002 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_gate | validation | 4 | 0 | 0.45116999010000003 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_value | validation | 4 | 0 | 0.03500454679999998 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_out | validation | 4 | 0 | 0.53738705919 | 6 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.0106839621 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_gate | test | 5 | 0 | 0.058505603399999995 | 15 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_value | test | 5 | 0 | 0.002652430799999994 | 0 | alignment_gap |
| 30min | learned_k4 | training_objective | ffn_out | test | 5 | 1 | 0.015840268299999988 | 34 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn | discovery | 12 | 0 | 0.0043367900999999875 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_gate | discovery | 12 | 0 | 0.012699285700000007 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_value | discovery | 12 | 0 | 0.0025323769999999746 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_out | discovery | 12 | 0 | 0.11817670930000002 | 58 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.004165880999999927 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_gate | holdout | 8 | 0 | 0.010785876099999925 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_value | holdout | 8 | 0 | 0.0026104520999999936 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_out | holdout | 8 | 0 | 0.1045226038 | 10 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 0 | 0.03664343410000004 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_gate | validation | 4 | 0 | 0.12100039349999991 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_value | validation | 4 | 0 | 0.017131084600000013 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_out | validation | 4 | 0 | 0.4932207044 | 6 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn | test | 5 | 0 | 0.003680095300000019 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_gate | test | 5 | 0 | 0.012114845200000057 | 11 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_value | test | 5 | 0 | 0.002095681700000074 | 0 | alignment_gap |
| 30min | learned_k4 | projected_inflow_mae | ffn_out | test | 5 | 1 | 0.0039817836700000026 | 36 | alignment_gap |
| 1h | manual | training_objective | ffn | discovery | 12 | 0 | 0.05153487350000008 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_gate | discovery | 12 | 0 | 0.15151101229999997 | 49 | alignment_gap |
| 1h | manual | training_objective | ffn_value | discovery | 12 | 0 | 0.029125520699999963 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_out | discovery | 12 | 0 | 0.19007926410000003 | 11 | alignment_gap |
| 1h | manual | training_objective | ffn | holdout | 8 | 0 | 0.04789421930000004 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_gate | holdout | 8 | 0 | 0.15612740790000001 | 34 | alignment_gap |
| 1h | manual | training_objective | ffn_value | holdout | 8 | 0 | 0.027967708000000036 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_out | holdout | 8 | 0 | 0.22865124860000002 | 2 | alignment_gap |
| 1h | manual | training_objective | ffn | validation | 4 | 0 | 0.12271781120000003 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_gate | validation | 4 | 0 | 0.32116692370000005 | 16 | alignment_gap |
| 1h | manual | training_objective | ffn_value | validation | 4 | 0 | 0.07067248309999996 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_out | validation | 4 | 0 | 0.21550433360000001 | 8 | alignment_gap |
| 1h | manual | training_objective | ffn | test | 5 | 0 | 0.08020977610000002 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_gate | test | 5 | 0 | 0.1976856279 | 20 | alignment_gap |
| 1h | manual | training_objective | ffn_value | test | 5 | 0 | 0.049658597299999996 | 0 | alignment_gap |
| 1h | manual | training_objective | ffn_out | test | 5 | 0 | 0.10756715596 | 30 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn | discovery | 12 | 0 | 0.005585837799999993 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_gate | discovery | 12 | 0 | 0.01909061869999995 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_value | discovery | 12 | 0 | 0.002169447300000016 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_out | discovery | 12 | 0 | 0.16392575660000003 | 26 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0070484113000000015 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_gate | holdout | 8 | 0 | 0.026375060399999928 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_value | holdout | 8 | 0 | 0.0023181004000000227 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_out | holdout | 8 | 0 | 0.2223907275 | 9 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn | validation | 4 | 0 | 0.008087451099999976 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_gate | validation | 4 | 0 | 0.01744481099999995 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_value | validation | 4 | 0 | 9.586689999996345e-05 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_out | validation | 4 | 0 | 0.1156243609 | 7 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn | test | 5 | 0 | -0.0007819233000000425 | 0 | opposes |
| 1h | manual | projected_inflow_mae | ffn_gate | test | 5 | 0 | -0.007322592000000072 | 2 | opposes |
| 1h | manual | projected_inflow_mae | ffn_value | test | 5 | 0 | 0.002191472500000069 | 0 | alignment_gap |
| 1h | manual | projected_inflow_mae | ffn_out | test | 5 | 3 | 0.09514965129 | 35 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn | discovery | 12 | 0 | 0.03571265420000003 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_gate | discovery | 12 | 0 | 0.12123937919999994 | 46 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_value | discovery | 12 | 0 | 0.018503001200000035 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_out | discovery | 12 | 0 | 0.12762972870000006 | 19 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.05055963090000004 | 1 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_gate | holdout | 8 | 0 | 0.1299363551 | 35 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_value | holdout | 8 | 0 | 0.032727906999999945 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_out | holdout | 8 | 0 | 0.14224393149999998 | 12 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn | validation | 4 | 0 | 0.02107390109999996 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_gate | validation | 4 | 0 | 0.03588086230000004 | 15 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_value | validation | 4 | 0 | 0.009885019900000014 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_out | validation | 4 | 0 | 0.23851668450000002 | 11 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.07573217370000007 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_gate | test | 5 | 0 | 0.18439714079999997 | 23 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_value | test | 5 | 0 | 0.04788325920000003 | 0 | alignment_gap |
| 1h | learned_k4 | training_objective | ffn_out | test | 5 | 0 | 0.1296955956 | 41 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn | discovery | 12 | 0 | 0.004452421500000026 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_gate | discovery | 12 | 0 | 0.012126545600000038 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_value | discovery | 12 | 0 | 0.002169682999999978 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_out | discovery | 12 | 0 | 0.10642334259999997 | 104 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0022232076000000545 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_gate | holdout | 8 | 0 | 0.006694608800000057 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_value | holdout | 8 | 0 | 0.0006241040999999115 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_out | holdout | 8 | 0 | 0.1031256425 | 20 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 0 | 0.007093705500000103 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_gate | validation | 4 | 0 | 0.01399916890000008 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_value | validation | 4 | 0 | 0.0038886817000000073 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_out | validation | 4 | 0 | 0.2108458789 | 8 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn | test | 5 | 0 | 0.0028620695000000085 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_gate | test | 5 | 0 | -0.008408025900000005 | 3 | opposes |
| 1h | learned_k4 | projected_inflow_mae | ffn_value | test | 5 | 0 | 0.004448668299999903 | 0 | alignment_gap |
| 1h | learned_k4 | projected_inflow_mae | ffn_out | test | 5 | 0 | 0.10345741316 | 42 | alignment_gap |
| 2h | manual | training_objective | ffn | discovery | 12 | 1 | 0.20724923869999998 | 166 | alignment_gap |
| 2h | manual | training_objective | ffn_gate | discovery | 12 | 0 | 0.2108630342 | 138 | alignment_gap |
| 2h | manual | training_objective | ffn_value | discovery | 12 | 1 | 0.1929578442 | 171 | alignment_gap |
| 2h | manual | training_objective | ffn_out | discovery | 12 | 0 | 0.15059867870000004 | 20 | alignment_gap |
| 2h | manual | training_objective | ffn | holdout | 8 | 1 | 0.0653612063 | 57 | alignment_gap |
| 2h | manual | training_objective | ffn_gate | holdout | 8 | 1 | 0.09948103829999999 | 56 | alignment_gap |
| 2h | manual | training_objective | ffn_value | holdout | 8 | 1 | 0.05095212399999996 | 59 | alignment_gap |
| 2h | manual | training_objective | ffn_out | holdout | 8 | 0 | 0.10141135900000003 | 11 | alignment_gap |
| 2h | manual | training_objective | ffn | validation | 4 | 1 | -0.03182915405 | 17 | opposes |
| 2h | manual | training_objective | ffn_gate | validation | 4 | 1 | 0.17257903309 | 18 | alignment_gap |
| 2h | manual | training_objective | ffn_value | validation | 4 | 2 | -0.059072627429999996 | 16 | insufficient |
| 2h | manual | training_objective | ffn_out | validation | 4 | 1 | 0.26483980531999995 | 17 | alignment_gap |
| 2h | manual | training_objective | ffn | test | 5 | 5 | 0.03272753799999999 | 36 | supports_partial |
| 2h | manual | training_objective | ffn_gate | test | 5 | 5 | 0.0020569297000000014 | 36 | supports_partial |
| 2h | manual | training_objective | ffn_value | test | 5 | 5 | 0.0280530284 | 36 | supports_partial |
| 2h | manual | training_objective | ffn_out | test | 5 | 2 | -0.030052745595999998 | 29 | insufficient |
| 2h | manual | projected_inflow_mae | ffn | discovery | 12 | 4 | 0.18888548329 | 179 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_gate | discovery | 12 | 2 | 0.1970545205 | 149 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_value | discovery | 12 | 4 | 0.16866340632 | 182 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_out | discovery | 12 | 2 | 0.144306922 | 133 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn | holdout | 8 | 1 | 0.07995819579999999 | 57 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_gate | holdout | 8 | 1 | 0.10671107669999999 | 60 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_value | holdout | 8 | 1 | 0.0697038841 | 60 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_out | holdout | 8 | 0 | 0.09292848819999996 | 43 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn | validation | 4 | 1 | -0.14551943277 | 16 | opposes |
| 2h | manual | projected_inflow_mae | ffn_gate | validation | 4 | 2 | 0.02180431237 | 14 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn_value | validation | 4 | 2 | -0.17105425651 | 18 | insufficient |
| 2h | manual | projected_inflow_mae | ffn_out | validation | 4 | 3 | 0.190578806237 | 18 | alignment_gap |
| 2h | manual | projected_inflow_mae | ffn | test | 5 | 4 | 0.02558646990000002 | 35 | supports_partial |
| 2h | manual | projected_inflow_mae | ffn_gate | test | 5 | 4 | 0.032033631600000015 | 35 | supports_partial |
| 2h | manual | projected_inflow_mae | ffn_value | test | 5 | 4 | 0.02351482129999999 | 36 | supports_partial |
| 2h | manual | projected_inflow_mae | ffn_out | test | 5 | 4 | -0.01445569205000001 | 33 | insufficient |
| 2h | learned_k4 | training_objective | ffn | discovery | 12 | 1 | 0.09341278540000003 | 292 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_gate | discovery | 12 | 0 | 0.07666389900000001 | 240 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_value | discovery | 12 | 1 | 0.0767082563 | 300 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_out | discovery | 12 | 0 | 0.1515329828 | 46 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn | holdout | 8 | 1 | 0.11468250690000001 | 144 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_gate | holdout | 8 | 0 | 0.09800389969999995 | 119 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_value | holdout | 8 | 1 | 0.10918112470000002 | 144 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_out | holdout | 8 | 0 | 0.12344987030000004 | 9 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn | validation | 4 | 2 | 0.24912230301 | 28 | insufficient |
| 2h | learned_k4 | training_objective | ffn_gate | validation | 4 | 1 | 0.21118164863 | 28 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn_value | validation | 4 | 2 | 0.24280816685 | 27 | insufficient |
| 2h | learned_k4 | training_objective | ffn_out | validation | 4 | 0 | 0.35449290715000004 | 19 | alignment_gap |
| 2h | learned_k4 | training_objective | ffn | test | 5 | 3 | 0.009380554259999993 | 48 | insufficient |
| 2h | learned_k4 | training_objective | ffn_gate | test | 5 | 5 | -0.04134754884000001 | 51 | insufficient |
| 2h | learned_k4 | training_objective | ffn_value | test | 5 | 3 | 0.010333307149999998 | 48 | insufficient |
| 2h | learned_k4 | training_objective | ffn_out | test | 5 | 2 | -0.04545031903 | 43 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | ffn | discovery | 12 | 2 | 0.12647940350000003 | 340 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn_gate | discovery | 12 | 1 | 0.11319480030000001 | 266 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn_value | discovery | 12 | 2 | 0.11468179999999999 | 342 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn_out | discovery | 12 | 1 | 0.12811643121 | 300 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 1 | 0.09044988180000002 | 131 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn_gate | holdout | 8 | 0 | 0.107891299 | 118 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn_value | holdout | 8 | 1 | 0.08388969540000002 | 131 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn_out | holdout | 8 | 0 | 0.10186689930000001 | 80 | alignment_gap |
| 2h | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 3 | 0.28873911965 | 29 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | ffn_gate | validation | 4 | 2 | 0.23424383788 | 26 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | ffn_value | validation | 4 | 3 | 0.27961679004 | 29 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | ffn_out | validation | 4 | 3 | 0.35365109492 | 26 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | ffn | test | 5 | 3 | 0.007439039199999997 | 47 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | ffn_gate | test | 5 | 4 | 0.009689789700000007 | 47 | supports_partial |
| 2h | learned_k4 | projected_inflow_mae | ffn_value | test | 5 | 3 | 0.008563707199999993 | 48 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | ffn_out | test | 5 | 4 | -0.03605446518000001 | 47 | insufficient |
| day | manual | training_objective | ffn | discovery | 12 | 0 | 0.37423540040000003 | 92 | alignment_gap |
| day | manual | training_objective | ffn_gate | discovery | 12 | 0 | 0.13730181369999994 | 6 | alignment_gap |
| day | manual | training_objective | ffn_value | discovery | 12 | 0 | 0.43189181439999996 | 118 | alignment_gap |
| day | manual | training_objective | ffn_out | discovery | 12 | 0 | 0.15180067869999997 | 0 | alignment_gap |
| day | manual | training_objective | ffn | holdout | 8 | 0 | 0.3672126607 | 45 | alignment_gap |
| day | manual | training_objective | ffn_gate | holdout | 8 | 0 | 0.1697524414 | 0 | alignment_gap |
| day | manual | training_objective | ffn_value | holdout | 8 | 0 | 0.4080331703 | 53 | alignment_gap |
| day | manual | training_objective | ffn_out | holdout | 8 | 0 | 0.15215035559999995 | 1 | alignment_gap |
| day | manual | training_objective | ffn | validation | 4 | 3 | 0.81505718729 | 18 | supports_partial |
| day | manual | training_objective | ffn_gate | validation | 4 | 0 | 0.43696725049999996 | 17 | alignment_gap |
| day | manual | training_objective | ffn_value | validation | 4 | 3 | 0.90854787263 | 18 | supports_partial |
| day | manual | training_objective | ffn_out | validation | 4 | 2 | 0.13495548422 | 13 | alignment_gap |
| day | manual | training_objective | ffn | test | 5 | 0 | 0.18410005219999998 | 4 | alignment_gap |
| day | manual | training_objective | ffn_gate | test | 5 | 0 | 0.03275308479999994 | 3 | alignment_gap |
| day | manual | training_objective | ffn_value | test | 5 | 0 | 0.22957489080000004 | 5 | alignment_gap |
| day | manual | training_objective | ffn_out | test | 5 | 0 | 0.0031742938000000054 | 21 | alignment_gap |
| day | manual | projected_inflow_mae | ffn | discovery | 12 | 10 | 0.70618040593 | 220 | supports_partial |
| day | manual | projected_inflow_mae | ffn_gate | discovery | 12 | 2 | 0.5190549934199999 | 177 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_value | discovery | 12 | 10 | 0.75793447849 | 233 | supports_partial |
| day | manual | projected_inflow_mae | ffn_out | discovery | 12 | 0 | 0.1526743814 | 27 | alignment_gap |
| day | manual | projected_inflow_mae | ffn | holdout | 8 | 4 | 0.5878676715 | 80 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_gate | holdout | 8 | 1 | 0.4893157166 | 62 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_value | holdout | 8 | 4 | 0.60483116474 | 80 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_out | holdout | 8 | 1 | 0.1571690166 | 29 | alignment_gap |
| day | manual | projected_inflow_mae | ffn | validation | 4 | 4 | 1.0009123861 | 24 | supports_partial |
| day | manual | projected_inflow_mae | ffn_gate | validation | 4 | 4 | 0.6951629895 | 24 | supports_partial |
| day | manual | projected_inflow_mae | ffn_value | validation | 4 | 4 | 1.0835429132 | 24 | supports_partial |
| day | manual | projected_inflow_mae | ffn_out | validation | 4 | 2 | 0.15543041873 | 17 | insufficient |
| day | manual | projected_inflow_mae | ffn | test | 5 | 1 | 0.15582988940000003 | 28 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_gate | test | 5 | 1 | 0.044849482400000015 | 26 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_value | test | 5 | 1 | 0.18983616939999998 | 30 | alignment_gap |
| day | manual | projected_inflow_mae | ffn_out | test | 5 | 1 | 0.0012201503599999983 | 27 | alignment_gap |
| day | learned_k4 | training_objective | ffn | discovery | 12 | 0 | 0.5499135077999999 | 319 | alignment_gap |
| day | learned_k4 | training_objective | ffn_gate | discovery | 12 | 0 | 0.3629762112 | 232 | alignment_gap |
| day | learned_k4 | training_objective | ffn_value | discovery | 12 | 0 | 0.5762855627000001 | 340 | alignment_gap |
| day | learned_k4 | training_objective | ffn_out | discovery | 12 | 0 | 0.20529725180000002 | 18 | alignment_gap |
| day | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.5718173681000001 | 152 | alignment_gap |
| day | learned_k4 | training_objective | ffn_gate | holdout | 8 | 0 | 0.36677915850000004 | 96 | alignment_gap |
| day | learned_k4 | training_objective | ffn_value | holdout | 8 | 0 | 0.6068498296 | 161 | alignment_gap |
| day | learned_k4 | training_objective | ffn_out | holdout | 8 | 0 | 0.17133093670000005 | 12 | alignment_gap |
| day | learned_k4 | training_objective | ffn | validation | 4 | 3 | 0.72754499175 | 31 | supports_partial |
| day | learned_k4 | training_objective | ffn_gate | validation | 4 | 0 | 0.5411736087 | 29 | alignment_gap |
| day | learned_k4 | training_objective | ffn_value | validation | 4 | 3 | 0.75018033513 | 32 | supports_partial |
| day | learned_k4 | training_objective | ffn_out | validation | 4 | 0 | 0.2443707626 | 19 | alignment_gap |
| day | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.6615072452999999 | 55 | alignment_gap |
| day | learned_k4 | training_objective | ffn_gate | test | 5 | 0 | 0.15261011740000002 | 25 | alignment_gap |
| day | learned_k4 | training_objective | ffn_value | test | 5 | 0 | 0.77717475262 | 56 | alignment_gap |
| day | learned_k4 | training_objective | ffn_out | test | 5 | 1 | 0.07464864317999999 | 55 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn | discovery | 12 | 6 | 0.60322292158 | 402 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn_gate | discovery | 12 | 2 | 0.48623272816 | 340 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn_value | discovery | 12 | 11 | 0.6125921226218 | 405 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_out | discovery | 12 | 0 | 0.2433662587 | 238 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 7 | 0.68589146435 | 175 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_gate | holdout | 8 | 2 | 0.50917958605 | 158 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn_value | holdout | 8 | 8 | 0.71227393687 | 179 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_out | holdout | 8 | 1 | 0.2163146769 | 90 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 4 | 0.6859056205 | 32 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_gate | validation | 4 | 4 | 0.48584951470000004 | 33 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_value | validation | 4 | 4 | 0.7210823026000001 | 32 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_out | validation | 4 | 2 | 0.25556699628 | 28 | alignment_gap |
| day | learned_k4 | projected_inflow_mae | ffn | test | 5 | 5 | 0.86457635427 | 56 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_gate | test | 5 | 5 | 0.47842363109 | 62 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_value | test | 5 | 5 | 0.93430425581 | 56 | supports_partial |
| day | learned_k4 | projected_inflow_mae | ffn_out | test | 5 | 4 | 0.1324551106 | 64 | supports_partial |

support_dates, same_direction_dates, and the denominator are the dates where both within and between pairs exist. The ratio cannot exceed 1. A positive between cosine is alignment_gap, not a negative conflict. Same-day between-class stays in the pair table and is not this count. ffn_value is separate from the full FFN.

### Q5 虚拟更新是否出现同类受益、异类受损

| 频率 | 分组 | 目标 | 范围 | 子集 | 有效日期 | 同向日期 | 效应 | 反例 | 判定 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| 30min | manual | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | manual | training_objective | gate | holdout |  |  |  |  | not_requested |
| 30min | manual | training_objective | gate | validation |  |  |  |  | not_requested |
| 30min | manual | training_objective | gate | test |  |  |  |  | not_requested |
| 30min | manual | training_objective | value | holdout |  |  |  |  | not_requested |
| 30min | manual | training_objective | value | validation |  |  |  |  | not_requested |
| 30min | manual | training_objective | value | test |  |  |  |  | not_requested |
| 30min | manual | training_objective | out | holdout |  |  |  |  | not_requested |
| 30min | manual | training_objective | out | validation |  |  |  |  | not_requested |
| 30min | manual | training_objective | out | test |  |  |  |  | not_requested |
| 30min | manual | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| 30min | manual | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| 30min | manual | training_objective | selective_channels | test |  |  |  |  | not_requested |
| 30min | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 30min | learned_k4 | training_objective | gate | holdout |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | gate | validation |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | gate | test |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | value | holdout |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | value | validation |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | value | test |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | out | holdout |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | out | validation |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | out | test |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | selective_channels | test |  |  |  |  | not_requested |
| 30min |  |  | rho_sensitivity |  | 3 |  |  |  | not_in_main_step |
| 1h | manual | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | manual | training_objective | gate | holdout |  |  |  |  | not_requested |
| 1h | manual | training_objective | gate | validation |  |  |  |  | not_requested |
| 1h | manual | training_objective | gate | test |  |  |  |  | not_requested |
| 1h | manual | training_objective | value | holdout |  |  |  |  | not_requested |
| 1h | manual | training_objective | value | validation |  |  |  |  | not_requested |
| 1h | manual | training_objective | value | test |  |  |  |  | not_requested |
| 1h | manual | training_objective | out | holdout |  |  |  |  | not_requested |
| 1h | manual | training_objective | out | validation |  |  |  |  | not_requested |
| 1h | manual | training_objective | out | test |  |  |  |  | not_requested |
| 1h | manual | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| 1h | manual | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| 1h | manual | training_objective | selective_channels | test |  |  |  |  | not_requested |
| 1h | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 1h | learned_k4 | training_objective | gate | holdout |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | gate | validation |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | gate | test |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | value | holdout |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | value | validation |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | value | test |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | out | holdout |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | out | validation |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | out | test |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | selective_channels | test |  |  |  |  | not_requested |
| 1h |  |  | rho_sensitivity |  | 3 |  |  |  | not_in_main_step |
| 2h | manual | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | manual | training_objective | gate | holdout |  |  |  |  | not_requested |
| 2h | manual | training_objective | gate | validation |  |  |  |  | not_requested |
| 2h | manual | training_objective | gate | test |  |  |  |  | not_requested |
| 2h | manual | training_objective | value | holdout |  |  |  |  | not_requested |
| 2h | manual | training_objective | value | validation |  |  |  |  | not_requested |
| 2h | manual | training_objective | value | test |  |  |  |  | not_requested |
| 2h | manual | training_objective | out | holdout |  |  |  |  | not_requested |
| 2h | manual | training_objective | out | validation |  |  |  |  | not_requested |
| 2h | manual | training_objective | out | test |  |  |  |  | not_requested |
| 2h | manual | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| 2h | manual | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| 2h | manual | training_objective | selective_channels | test |  |  |  |  | not_requested |
| 2h | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| 2h | learned_k4 | training_objective | gate | holdout |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | gate | validation |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | gate | test |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | value | holdout |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | value | validation |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | value | test |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | out | holdout |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | out | validation |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | out | test |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | selective_channels | test |  |  |  |  | not_requested |
| 2h |  |  | rho_sensitivity |  | 3 |  |  |  | not_in_main_step |
| day | manual | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | manual | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | manual | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | manual | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | manual | training_objective | gate | holdout |  |  |  |  | not_requested |
| day | manual | training_objective | gate | validation |  |  |  |  | not_requested |
| day | manual | training_objective | gate | test |  |  |  |  | not_requested |
| day | manual | training_objective | value | holdout |  |  |  |  | not_requested |
| day | manual | training_objective | value | validation |  |  |  |  | not_requested |
| day | manual | training_objective | value | test |  |  |  |  | not_requested |
| day | manual | training_objective | out | holdout |  |  |  |  | not_requested |
| day | manual | training_objective | out | validation |  |  |  |  | not_requested |
| day | manual | training_objective | out | test |  |  |  |  | not_requested |
| day | manual | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| day | manual | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| day | manual | training_objective | selective_channels | test |  |  |  |  | not_requested |
| day | learned_k4 | projected_inflow_mae | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | gate | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | gate | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | gate | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | value | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | value | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | value | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | out | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | out | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | out | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_channels | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_channels | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | projected_inflow_mae | selective_channels | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | training_objective | ffn | holdout | 8 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | training_objective | ffn | validation | 4 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | training_objective | ffn | test | 5 | 0 | 0.0 | 0 | insufficient |
| day | learned_k4 | training_objective | gate | holdout |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | gate | validation |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | gate | test |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | value | holdout |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | value | validation |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | value | test |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | out | holdout |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | out | validation |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | out | test |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | selective_channels | holdout |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | selective_channels | validation |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | selective_channels | test |  |  |  |  | not_requested |
| day |  |  | rho_sensitivity |  | 3 |  |  |  | not_in_main_step |

Valid comparable dates per source: {'am': 8, 'off': 8, 'pm': 8}. Below threshold: {}. Missing or invalid frozen targets: []. Natural absence of self or cross: []. Self/cross lost on restriction: []. Source-level signals: ['am@2023_04_02: self=0.1784, cross=0.2154', 'off@2023_04_02: self=0.2717, cross=0.1677', 'pm@2023_04_02: self=0.1577, cross=0.2222', 'am@2023_04_06: self=0.1681, cross=0.1751', 'off@2023_04_06: self=0.1782, cross=0.1672', 'pm@2023_04_06: self=0.1674, cross=0.1699', 'am@2023_04_07: self=0.1672, cross=0.1719', 'off@2023_04_07: self=0.1685, cross=0.168']. Both target types require all, weighted and three random controls.

### Q7/Q8 下一步是否值得训练分化模型

| 频率 | 分组 | 目标 | 范围 | 子集 | 有效日期 | 同向日期 | 效应 | 反例 | 判定 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| 30min | manual | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | manual | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | manual | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | manual | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | manual | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | manual | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | manual | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| 30min | manual | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| 30min | manual | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| 30min | manual | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| 30min | learned_k4 | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | learned_k4 | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | learned_k4 | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | learned_k4 | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | learned_k4 | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | learned_k4 | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 30min | learned_k4 | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| 30min | learned_k4 | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| 1h | manual | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | manual | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | manual | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | manual | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | manual | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | manual | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | manual | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| 1h | manual | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| 1h | manual | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| 1h | manual | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| 1h | learned_k4 | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | learned_k4 | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | learned_k4 | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | learned_k4 | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | learned_k4 | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | learned_k4 | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 1h | learned_k4 | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| 1h | learned_k4 | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| 2h | manual | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | manual | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | manual | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | manual | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | manual | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | manual | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | manual | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| 2h | manual | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| 2h | manual | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| 2h | manual | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| 2h | learned_k4 | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | learned_k4 | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | learned_k4 | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | learned_k4 | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | learned_k4 | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | learned_k4 | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| 2h | learned_k4 | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| 2h | learned_k4 | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| day | manual | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | manual | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | manual | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | manual | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | manual | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | manual | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | manual | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| day | manual | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| day | manual | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| day | manual | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |
| day | learned_k4 | projected_inflow_mae | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | learned_k4 | projected_inflow_mae | gate | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | learned_k4 | projected_inflow_mae | value | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | learned_k4 | projected_inflow_mae | out | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | learned_k4 | projected_inflow_mae | selective_channels | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | learned_k4 | training_objective | ffn | holdout+validation+test | 8 | 0 | 0.0 | 0 | inconclusive |
| day | learned_k4 | training_objective | gate | holdout+validation+test |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | value | holdout+validation+test |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | out | holdout+validation+test |  |  |  |  | not_requested |
| day | learned_k4 | training_objective | selective_channels | holdout+validation+test |  |  |  |  | not_requested |

逐候选说明和共同日期见下列记录。完整窗口键、各层独立支持量、共同方向分母和通道索引见 `tables/evidence_decisions.csv`。

- `30min / manual / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / manual / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / manual / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / manual / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / manual / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 0ef30d46; am: 997bda7e/0ef30d46 5/16; off: 9e6822d9/0ef30d46 5/16; pm: dbf135bb/0ef30d46 3/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `30min / manual / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / manual / training_objective / gate` · `not_requested`。training submodule disabled
- `30min / manual / training_objective / value` · `not_requested`。training submodule disabled
- `30min / manual / training_objective / out` · `not_requested`。training submodule disabled
- `30min / manual / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `30min / learned_k4 / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / learned_k4 / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / learned_k4 / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / learned_k4 / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / learned_k4 / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 057d200b; 0: e109453c/057d200b 5/16; 1: b39444d4/057d200b 5/16; 2: 25b5f1ef/057d200b 3/16; 3: b31f48c8/057d200b 7/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `30min / learned_k4 / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `30min / learned_k4 / training_objective / gate` · `not_requested`。training submodule disabled
- `30min / learned_k4 / training_objective / value` · `not_requested`。training submodule disabled
- `30min / learned_k4 / training_objective / out` · `not_requested`。training submodule disabled
- `30min / learned_k4 / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `1h / manual / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / manual / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / manual / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / manual / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / manual / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 45977e0d; am: d80458e8/45977e0d 5/16; off: 87380726/45977e0d 3/16; pm: 0504e992/45977e0d 4/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `1h / manual / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / manual / training_objective / gate` · `not_requested`。training submodule disabled
- `1h / manual / training_objective / value` · `not_requested`。training submodule disabled
- `1h / manual / training_objective / out` · `not_requested`。training submodule disabled
- `1h / manual / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `1h / learned_k4 / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / learned_k4 / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / learned_k4 / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / learned_k4 / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / learned_k4 / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 4539142c; 0: 3137d5e2/4539142c 4/16; 1: 58bb6c64/4539142c 3/16; 2: 97e2d4fc/4539142c 6/16; 3: b9a96b88/4539142c 3/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `1h / learned_k4 / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `1h / learned_k4 / training_objective / gate` · `not_requested`。training submodule disabled
- `1h / learned_k4 / training_objective / value` · `not_requested`。training submodule disabled
- `1h / learned_k4 / training_objective / out` · `not_requested`。training submodule disabled
- `1h / learned_k4 / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `2h / manual / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / manual / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / manual / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / manual / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / manual / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 3ad6a4af; am: 37f4e045/3ad6a4af 2/16; off: 9bb49890/3ad6a4af 7/16; pm: 173c0996/3ad6a4af 3/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `2h / manual / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / manual / training_objective / gate` · `not_requested`。training submodule disabled
- `2h / manual / training_objective / value` · `not_requested`。training submodule disabled
- `2h / manual / training_objective / out` · `not_requested`。training submodule disabled
- `2h / manual / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `2h / learned_k4 / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / learned_k4 / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / learned_k4 / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / learned_k4 / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / learned_k4 / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D d1391536; 0: 00c912cd/d1391536 0/16; 1: 363ef690/d1391536 3/16; 2: 7ed7b274/d1391536 5/16; 3: 0f8a9216/d1391536 6/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `2h / learned_k4 / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `2h / learned_k4 / training_objective / gate` · `not_requested`。training submodule disabled
- `2h / learned_k4 / training_objective / value` · `not_requested`。training submodule disabled
- `2h / learned_k4 / training_objective / out` · `not_requested`。training submodule disabled
- `2h / learned_k4 / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `day / manual / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / manual / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / manual / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / manual / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / manual / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 755c7dfe; am: 94337c5e/755c7dfe 3/16; off: 36ec17fb/755c7dfe 4/16; pm: b18424b7/755c7dfe 3/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `day / manual / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / manual / training_objective / gate` · `not_requested`。training submodule disabled
- `day / manual / training_objective / value` · `not_requested`。training submodule disabled
- `day / manual / training_objective / out` · `not_requested`。training submodule disabled
- `day / manual / training_objective / selective_channels` · `not_requested`。training submodule disabled
- `day / learned_k4 / projected_inflow_mae / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / learned_k4 / projected_inflow_mae / gate` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / learned_k4 / projected_inflow_mae / value` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / learned_k4 / projected_inflow_mae / out` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / learned_k4 / projected_inflow_mae / selective_channels` · `inconclusive`。The measured channel sets could not be confirmed on the common evidence. Channel identity: D 848283cb; 0: 965b13ef/848283cb 3/16; 1: aed871cc/848283cb 3/16; 2: 5de8be43/848283cb 3/16; 3: 3592c3f7/848283cb 4/16. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E2': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E2': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E2': 5}
- `day / learned_k4 / training_objective / ffn` · `inconclusive`。Matched E4 verdicts: holdout=insufficient, validation=insufficient, test=insufficient. holdout ['2023_04_02', '2023_04_06', '2023_04_07', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_20', '2023_04_21']: E4 0/8 (counter 0); independent {'E1': 8, 'E4': 8, 'E3': 8} | validation ['2023_04_22', '2023_04_23', '2023_04_24', '2023_04_25']: E4 0/4 (counter 0); independent {'E1': 4, 'E4': 4, 'E3': 4} | test ['2023_04_26', '2023_04_27', '2023_04_28', '2023_04_29', '2023_04_30']: E4 0/5 (counter 0); independent {'E1': 5, 'E4': 5, 'E3': 5}
- `day / learned_k4 / training_objective / gate` · `not_requested`。training submodule disabled
- `day / learned_k4 / training_objective / value` · `not_requested`。training submodule disabled
- `day / learned_k4 / training_objective / out` · `not_requested`。training submodule disabled
- `day / learned_k4 / training_objective / selective_channels` · `not_requested`。training submodule disabled

## 判定边界

- E1 只说明隐藏通道使用是否可分。随机标签比较只用同一组日期和 seed 重算的 common 行，日期集合不同则不做正式比较。
- C 的正式配对表和 E2 使用从冻结请求与有效样本重建的同一份配对。两个目标各自核验。
- Q8 在每个 split 的共同日历日期重算适用证据。局部 projected inflow 的 C/D 比较还要求真实目标窗一致，包括采样 seed。
- reversed 要求 validation 和 test 在各自共同证据上实测方向相反，且两侧均达到日期门槛和 2/3 方向阈值。
- evaluation_specific 要求两个目标在共同日期和目标窗上充分测量，局部范围还要求两个目标的 D 掩码完全相同。训练子模块默认标记 not_requested。
- 局部通道候选逐类核对 C/D 实际使用的 16 个合法索引。整套集合相同才确认身份，局部重叠只记录交集数。
- 缺失、重复、未登记或非有限的必需记录让运行 incomplete，并只阻断依赖它们的候选。证据不足本身不使运行 incomplete。
- 小步长和正向 rho 不并入主步长结论。补充窗不进入主计划分母。
- 本报告不会创建训练配置。没有任何 supports 行时保持共享。

## 覆盖

| 阶段 | 频率 | split | 条件 | 请求 | 有效 | 失败 | 缺失 |
|---|---|---|---|---:|---:|---:|---:|
| activation | 30min | test | forward | 202 | 202 | 0 | 0 |
| activation | 30min | train | forward | 169 | 169 | 0 | 0 |
| activation | 30min | validation | forward | 161 | 161 | 0 | 0 |
| gradient | 30min | test | backward | 22 | 22 | 0 | 0 |
| gradient | 30min | test | backward | 22 | 22 | 0 | 0 |
| gradient | 30min | train | backward | 169 | 169 | 0 | 0 |
| gradient | 30min | train | backward | 169 | 169 | 0 | 0 |
| gradient | 30min | validation | backward | 17 | 17 | 0 | 0 |
| gradient | 30min | validation | backward | 17 | 17 | 0 | 0 |
| gradient | 30min | test | saliency | 22 | 22 | 0 | 0 |
| gradient | 30min | test | saliency | 22 | 22 | 0 | 0 |
| gradient | 30min | train | saliency | 169 | 169 | 0 | 0 |
| gradient | 30min | train | saliency | 169 | 169 | 0 | 0 |
| gradient | 30min | validation | saliency | 17 | 17 | 0 | 0 |
| gradient | 30min | validation | saliency | 17 | 17 | 0 | 0 |
| intervention | 30min | test | activation_top_own | 90 | 90 | 0 | 0 |
| intervention | 30min | test | global_top | 90 | 90 | 0 | 0 |
| intervention | 30min | test | matched_random | 270 | 270 | 0 | 0 |
| intervention | 30min | test | saliency_top_own | 90 | 90 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_0.5 | 18 | 18 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_1 | 18 | 18 | 0 | 0 |
| intervention | 30min | test | selective_top_foreign | 270 | 270 | 0 | 0 |
| intervention | 30min | test | selective_top_own | 90 | 90 | 0 | 0 |
| intervention | 30min | test | activation_top_own | 90 | 90 | 0 | 0 |
| intervention | 30min | test | global_top | 90 | 90 | 0 | 0 |
| intervention | 30min | test | matched_random | 270 | 270 | 0 | 0 |
| intervention | 30min | test | saliency_top_own | 90 | 90 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_0.5 | 18 | 18 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_1 | 18 | 18 | 0 | 0 |
| intervention | 30min | test | selective_top_foreign | 270 | 270 | 0 | 0 |
| intervention | 30min | test | selective_top_own | 90 | 90 | 0 | 0 |
| intervention | 30min | test | activation_top_own | 2 | 2 | 0 | 0 |
| intervention | 30min | test | global_top | 2 | 2 | 0 | 0 |
| intervention | 30min | test | matched_random | 6 | 6 | 0 | 0 |
| intervention | 30min | test | saliency_top_own | 2 | 2 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_0.5 | 2 | 2 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_1 | 2 | 2 | 0 | 0 |
| intervention | 30min | test | selective_top_foreign | 6 | 6 | 0 | 0 |
| intervention | 30min | test | selective_top_own | 2 | 2 | 0 | 0 |
| intervention | 30min | test | activation_top_own | 2 | 2 | 0 | 0 |
| intervention | 30min | test | global_top | 2 | 2 | 0 | 0 |
| intervention | 30min | test | matched_random | 6 | 6 | 0 | 0 |
| intervention | 30min | test | saliency_top_own | 2 | 2 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_0.5 | 2 | 2 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_1 | 2 | 2 | 0 | 0 |
| intervention | 30min | test | selective_top_foreign | 6 | 6 | 0 | 0 |
| intervention | 30min | test | selective_top_own | 2 | 2 | 0 | 0 |
| intervention | 30min | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | test | global_top | 75 | 75 | 0 | 0 |
| intervention | 30min | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | 30min | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 30min | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | 30min | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | test | global_top | 75 | 75 | 0 | 0 |
| intervention | 30min | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | 30min | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 30min | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 30min | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | 30min | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | train | activation_top_own | 29 | 29 | 0 | 0 |
| intervention | 30min | train | global_top | 29 | 29 | 0 | 0 |
| intervention | 30min | train | matched_random | 87 | 87 | 0 | 0 |
| intervention | 30min | train | saliency_top_own | 29 | 29 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_0.5 | 29 | 29 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_1 | 29 | 29 | 0 | 0 |
| intervention | 30min | train | selective_top_foreign | 87 | 87 | 0 | 0 |
| intervention | 30min | train | selective_top_own | 29 | 29 | 0 | 0 |
| intervention | 30min | train | activation_top_own | 29 | 29 | 0 | 0 |
| intervention | 30min | train | global_top | 29 | 29 | 0 | 0 |
| intervention | 30min | train | matched_random | 87 | 87 | 0 | 0 |
| intervention | 30min | train | saliency_top_own | 29 | 29 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_0.5 | 29 | 29 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_1 | 29 | 29 | 0 | 0 |
| intervention | 30min | train | selective_top_foreign | 87 | 87 | 0 | 0 |
| intervention | 30min | train | selective_top_own | 29 | 29 | 0 | 0 |
| intervention | 30min | train | activation_top_own | 3 | 3 | 0 | 0 |
| intervention | 30min | train | global_top | 3 | 3 | 0 | 0 |
| intervention | 30min | train | matched_random | 9 | 9 | 0 | 0 |
| intervention | 30min | train | saliency_top_own | 3 | 3 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_0.5 | 3 | 3 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_1 | 3 | 3 | 0 | 0 |
| intervention | 30min | train | selective_top_foreign | 9 | 9 | 0 | 0 |
| intervention | 30min | train | selective_top_own | 3 | 3 | 0 | 0 |
| intervention | 30min | train | activation_top_own | 3 | 3 | 0 | 0 |
| intervention | 30min | train | global_top | 3 | 3 | 0 | 0 |
| intervention | 30min | train | matched_random | 9 | 9 | 0 | 0 |
| intervention | 30min | train | saliency_top_own | 3 | 3 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_0.5 | 3 | 3 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_1 | 3 | 3 | 0 | 0 |
| intervention | 30min | train | selective_top_foreign | 9 | 9 | 0 | 0 |
| intervention | 30min | train | selective_top_own | 3 | 3 | 0 | 0 |
| intervention | 30min | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | 30min | train | global_top | 24 | 24 | 0 | 0 |
| intervention | 30min | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | 30min | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | 30min | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | 30min | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | 30min | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | 30min | train | global_top | 24 | 24 | 0 | 0 |
| intervention | 30min | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | 30min | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | 30min | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | 30min | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | 30min | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | 30min | validation | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | global_top | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | matched_random | 225 | 225 | 0 | 0 |
| intervention | 30min | validation | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 30min | validation | selective_top_foreign | 225 | 225 | 0 | 0 |
| intervention | 30min | validation | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | global_top | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | matched_random | 225 | 225 | 0 | 0 |
| intervention | 30min | validation | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 30min | validation | selective_top_foreign | 225 | 225 | 0 | 0 |
| intervention | 30min | validation | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 30min | validation | activation_top_own | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | global_top | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | matched_random | 3 | 3 | 0 | 0 |
| intervention | 30min | validation | saliency_top_own | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_0.5 | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_1 | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | selective_top_foreign | 3 | 3 | 0 | 0 |
| intervention | 30min | validation | selective_top_own | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | activation_top_own | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | global_top | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | matched_random | 3 | 3 | 0 | 0 |
| intervention | 30min | validation | saliency_top_own | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_0.5 | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_1 | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | selective_top_foreign | 3 | 3 | 0 | 0 |
| intervention | 30min | validation | selective_top_own | 1 | 1 | 0 | 0 |
| intervention | 30min | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | 30min | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | 30min | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | 30min | validation | selective_top_own | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | 30min | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | 30min | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | 30min | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | 30min | validation | selective_top_own | 60 | 60 | 0 | 0 |
| virtual | 30min | test | all | 18 | 18 | 0 | 0 |
| virtual | 30min | test | class | 72 | 72 | 0 | 0 |
| virtual | 30min | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 30min | test | random | 54 | 54 | 0 | 0 |
| virtual | 30min | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 30min | test | weighted | 18 | 18 | 0 | 0 |
| virtual | 30min | test | all | 18 | 18 | 0 | 0 |
| virtual | 30min | test | class | 72 | 72 | 0 | 0 |
| virtual | 30min | test | random | 54 | 54 | 0 | 0 |
| virtual | 30min | test | weighted | 18 | 18 | 0 | 0 |
| virtual | 30min | test | all | 18 | 18 | 0 | 0 |
| virtual | 30min | test | class | 72 | 72 | 0 | 0 |
| virtual | 30min | test | random | 54 | 54 | 0 | 0 |
| virtual | 30min | test | weighted | 18 | 18 | 0 | 0 |
| virtual | 30min | test | all | 18 | 18 | 0 | 0 |
| virtual | 30min | test | class | 72 | 72 | 0 | 0 |
| virtual | 30min | test | random | 54 | 54 | 0 | 0 |
| virtual | 30min | test | weighted | 18 | 18 | 0 | 0 |
| virtual | 30min | test | all | 18 | 18 | 0 | 0 |
| virtual | 30min | test | class | 72 | 72 | 0 | 0 |
| virtual | 30min | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 30min | test | random | 54 | 54 | 0 | 0 |
| virtual | 30min | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 30min | test | weighted | 18 | 18 | 0 | 0 |
| virtual | 30min | test | all | 18 | 18 | 0 | 0 |
| virtual | 30min | test | class | 72 | 72 | 0 | 0 |
| virtual | 30min | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 30min | test | random | 54 | 54 | 0 | 0 |
| virtual | 30min | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 30min | test | weighted | 18 | 18 | 0 | 0 |
| virtual | 30min | test | all | 15 | 15 | 0 | 0 |
| virtual | 30min | test | class | 45 | 45 | 0 | 0 |
| virtual | 30min | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | test | random | 45 | 45 | 0 | 0 |
| virtual | 30min | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | test | all | 15 | 15 | 0 | 0 |
| virtual | 30min | test | class | 45 | 45 | 0 | 0 |
| virtual | 30min | test | random | 45 | 45 | 0 | 0 |
| virtual | 30min | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | test | all | 15 | 15 | 0 | 0 |
| virtual | 30min | test | class | 45 | 45 | 0 | 0 |
| virtual | 30min | test | random | 45 | 45 | 0 | 0 |
| virtual | 30min | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | test | all | 15 | 15 | 0 | 0 |
| virtual | 30min | test | class | 45 | 45 | 0 | 0 |
| virtual | 30min | test | random | 45 | 45 | 0 | 0 |
| virtual | 30min | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | test | all | 15 | 15 | 0 | 0 |
| virtual | 30min | test | class | 45 | 45 | 0 | 0 |
| virtual | 30min | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | test | random | 45 | 45 | 0 | 0 |
| virtual | 30min | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | test | all | 15 | 15 | 0 | 0 |
| virtual | 30min | test | class | 45 | 45 | 0 | 0 |
| virtual | 30min | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | test | random | 45 | 45 | 0 | 0 |
| virtual | 30min | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | train | all | 29 | 29 | 0 | 0 |
| virtual | 30min | train | class | 116 | 116 | 0 | 0 |
| virtual | 30min | train | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 30min | train | random | 87 | 87 | 0 | 0 |
| virtual | 30min | train | small_step | 18 | 18 | 0 | 0 |
| virtual | 30min | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 30min | train | all | 29 | 29 | 0 | 0 |
| virtual | 30min | train | class | 116 | 116 | 0 | 0 |
| virtual | 30min | train | random | 87 | 87 | 0 | 0 |
| virtual | 30min | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 30min | train | all | 29 | 29 | 0 | 0 |
| virtual | 30min | train | class | 116 | 116 | 0 | 0 |
| virtual | 30min | train | random | 87 | 87 | 0 | 0 |
| virtual | 30min | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 30min | train | all | 29 | 29 | 0 | 0 |
| virtual | 30min | train | class | 116 | 116 | 0 | 0 |
| virtual | 30min | train | random | 87 | 87 | 0 | 0 |
| virtual | 30min | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 30min | train | all | 29 | 29 | 0 | 0 |
| virtual | 30min | train | class | 116 | 116 | 0 | 0 |
| virtual | 30min | train | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 30min | train | random | 87 | 87 | 0 | 0 |
| virtual | 30min | train | small_step | 18 | 18 | 0 | 0 |
| virtual | 30min | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 30min | train | all | 29 | 29 | 0 | 0 |
| virtual | 30min | train | class | 116 | 116 | 0 | 0 |
| virtual | 30min | train | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 30min | train | random | 87 | 87 | 0 | 0 |
| virtual | 30min | train | small_step | 18 | 18 | 0 | 0 |
| virtual | 30min | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 30min | train | all | 24 | 24 | 0 | 0 |
| virtual | 30min | train | class | 72 | 72 | 0 | 0 |
| virtual | 30min | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | train | random | 72 | 72 | 0 | 0 |
| virtual | 30min | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 30min | train | all | 24 | 24 | 0 | 0 |
| virtual | 30min | train | class | 72 | 72 | 0 | 0 |
| virtual | 30min | train | random | 72 | 72 | 0 | 0 |
| virtual | 30min | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 30min | train | all | 24 | 24 | 0 | 0 |
| virtual | 30min | train | class | 72 | 72 | 0 | 0 |
| virtual | 30min | train | random | 72 | 72 | 0 | 0 |
| virtual | 30min | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 30min | train | all | 24 | 24 | 0 | 0 |
| virtual | 30min | train | class | 72 | 72 | 0 | 0 |
| virtual | 30min | train | random | 72 | 72 | 0 | 0 |
| virtual | 30min | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 30min | train | all | 24 | 24 | 0 | 0 |
| virtual | 30min | train | class | 72 | 72 | 0 | 0 |
| virtual | 30min | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | train | random | 72 | 72 | 0 | 0 |
| virtual | 30min | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 30min | train | all | 24 | 24 | 0 | 0 |
| virtual | 30min | train | class | 72 | 72 | 0 | 0 |
| virtual | 30min | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | train | random | 72 | 72 | 0 | 0 |
| virtual | 30min | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 30min | validation | all | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | class | 60 | 60 | 0 | 0 |
| virtual | 30min | validation | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 30min | validation | random | 45 | 45 | 0 | 0 |
| virtual | 30min | validation | small_step | 18 | 18 | 0 | 0 |
| virtual | 30min | validation | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | all | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | class | 60 | 60 | 0 | 0 |
| virtual | 30min | validation | random | 45 | 45 | 0 | 0 |
| virtual | 30min | validation | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | all | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | class | 60 | 60 | 0 | 0 |
| virtual | 30min | validation | random | 45 | 45 | 0 | 0 |
| virtual | 30min | validation | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | all | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | class | 60 | 60 | 0 | 0 |
| virtual | 30min | validation | random | 45 | 45 | 0 | 0 |
| virtual | 30min | validation | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | all | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | class | 60 | 60 | 0 | 0 |
| virtual | 30min | validation | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 30min | validation | random | 45 | 45 | 0 | 0 |
| virtual | 30min | validation | small_step | 18 | 18 | 0 | 0 |
| virtual | 30min | validation | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | all | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | class | 60 | 60 | 0 | 0 |
| virtual | 30min | validation | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 30min | validation | random | 45 | 45 | 0 | 0 |
| virtual | 30min | validation | small_step | 18 | 18 | 0 | 0 |
| virtual | 30min | validation | weighted | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | all | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | class | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | random | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | all | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | class | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | random | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | all | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | class | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | random | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | all | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | class | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | random | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | all | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | class | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | random | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | all | 12 | 12 | 0 | 0 |
| virtual | 30min | validation | class | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | random | 36 | 36 | 0 | 0 |
| virtual | 30min | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 30min | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 30min |  | gate | 0 | 0 | 0 | 0 |
| virtual | 30min |  | value | 0 | 0 | 0 | 0 |
| virtual | 30min |  | out | 0 | 0 | 0 | 0 |
| virtual | 30min |  | selective_channels | 0 | 0 | 0 | 0 |
| activation | 1h | test | forward | 201 | 201 | 0 | 0 |
| activation | 1h | train | forward | 167 | 167 | 0 | 0 |
| activation | 1h | validation | forward | 162 | 162 | 0 | 0 |
| gradient | 1h | test | backward | 21 | 21 | 0 | 0 |
| gradient | 1h | test | backward | 21 | 21 | 0 | 0 |
| gradient | 1h | train | backward | 167 | 167 | 0 | 0 |
| gradient | 1h | train | backward | 167 | 167 | 0 | 0 |
| gradient | 1h | validation | backward | 18 | 18 | 0 | 0 |
| gradient | 1h | validation | backward | 18 | 18 | 0 | 0 |
| gradient | 1h | test | saliency | 21 | 21 | 0 | 0 |
| gradient | 1h | test | saliency | 21 | 21 | 0 | 0 |
| gradient | 1h | train | saliency | 167 | 167 | 0 | 0 |
| gradient | 1h | train | saliency | 167 | 167 | 0 | 0 |
| gradient | 1h | validation | saliency | 18 | 18 | 0 | 0 |
| gradient | 1h | validation | saliency | 18 | 18 | 0 | 0 |
| intervention | 1h | test | activation_top_own | 95 | 95 | 0 | 0 |
| intervention | 1h | test | global_top | 95 | 95 | 0 | 0 |
| intervention | 1h | test | matched_random | 285 | 285 | 0 | 0 |
| intervention | 1h | test | saliency_top_own | 95 | 95 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_0.5 | 19 | 19 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_1 | 19 | 19 | 0 | 0 |
| intervention | 1h | test | selective_top_foreign | 285 | 285 | 0 | 0 |
| intervention | 1h | test | selective_top_own | 95 | 95 | 0 | 0 |
| intervention | 1h | test | activation_top_own | 95 | 95 | 0 | 0 |
| intervention | 1h | test | global_top | 95 | 95 | 0 | 0 |
| intervention | 1h | test | matched_random | 285 | 285 | 0 | 0 |
| intervention | 1h | test | saliency_top_own | 95 | 95 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_0.5 | 19 | 19 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_1 | 19 | 19 | 0 | 0 |
| intervention | 1h | test | selective_top_foreign | 285 | 285 | 0 | 0 |
| intervention | 1h | test | selective_top_own | 95 | 95 | 0 | 0 |
| intervention | 1h | test | activation_top_own | 1 | 1 | 0 | 0 |
| intervention | 1h | test | global_top | 1 | 1 | 0 | 0 |
| intervention | 1h | test | matched_random | 3 | 3 | 0 | 0 |
| intervention | 1h | test | saliency_top_own | 1 | 1 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_0.5 | 1 | 1 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_1 | 1 | 1 | 0 | 0 |
| intervention | 1h | test | selective_top_foreign | 3 | 3 | 0 | 0 |
| intervention | 1h | test | selective_top_own | 1 | 1 | 0 | 0 |
| intervention | 1h | test | activation_top_own | 1 | 1 | 0 | 0 |
| intervention | 1h | test | global_top | 1 | 1 | 0 | 0 |
| intervention | 1h | test | matched_random | 3 | 3 | 0 | 0 |
| intervention | 1h | test | saliency_top_own | 1 | 1 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_0.5 | 1 | 1 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_1 | 1 | 1 | 0 | 0 |
| intervention | 1h | test | selective_top_foreign | 3 | 3 | 0 | 0 |
| intervention | 1h | test | selective_top_own | 1 | 1 | 0 | 0 |
| intervention | 1h | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 1h | test | global_top | 75 | 75 | 0 | 0 |
| intervention | 1h | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | 1h | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 1h | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | 1h | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 1h | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 1h | test | global_top | 75 | 75 | 0 | 0 |
| intervention | 1h | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | 1h | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 1h | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 1h | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | 1h | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 1h | train | activation_top_own | 27 | 27 | 0 | 0 |
| intervention | 1h | train | global_top | 27 | 27 | 0 | 0 |
| intervention | 1h | train | matched_random | 81 | 81 | 0 | 0 |
| intervention | 1h | train | saliency_top_own | 27 | 27 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_0.5 | 27 | 27 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_1 | 27 | 27 | 0 | 0 |
| intervention | 1h | train | selective_top_foreign | 81 | 81 | 0 | 0 |
| intervention | 1h | train | selective_top_own | 27 | 27 | 0 | 0 |
| intervention | 1h | train | activation_top_own | 27 | 27 | 0 | 0 |
| intervention | 1h | train | global_top | 27 | 27 | 0 | 0 |
| intervention | 1h | train | matched_random | 81 | 81 | 0 | 0 |
| intervention | 1h | train | saliency_top_own | 27 | 27 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_0.5 | 27 | 27 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_1 | 27 | 27 | 0 | 0 |
| intervention | 1h | train | selective_top_foreign | 81 | 81 | 0 | 0 |
| intervention | 1h | train | selective_top_own | 27 | 27 | 0 | 0 |
| intervention | 1h | train | activation_top_own | 5 | 5 | 0 | 0 |
| intervention | 1h | train | global_top | 5 | 5 | 0 | 0 |
| intervention | 1h | train | matched_random | 15 | 15 | 0 | 0 |
| intervention | 1h | train | saliency_top_own | 5 | 5 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_0.5 | 5 | 5 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_1 | 5 | 5 | 0 | 0 |
| intervention | 1h | train | selective_top_foreign | 15 | 15 | 0 | 0 |
| intervention | 1h | train | selective_top_own | 5 | 5 | 0 | 0 |
| intervention | 1h | train | activation_top_own | 5 | 5 | 0 | 0 |
| intervention | 1h | train | global_top | 5 | 5 | 0 | 0 |
| intervention | 1h | train | matched_random | 15 | 15 | 0 | 0 |
| intervention | 1h | train | saliency_top_own | 5 | 5 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_0.5 | 5 | 5 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_1 | 5 | 5 | 0 | 0 |
| intervention | 1h | train | selective_top_foreign | 15 | 15 | 0 | 0 |
| intervention | 1h | train | selective_top_own | 5 | 5 | 0 | 0 |
| intervention | 1h | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | 1h | train | global_top | 24 | 24 | 0 | 0 |
| intervention | 1h | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | 1h | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | 1h | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | 1h | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | 1h | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | 1h | train | global_top | 24 | 24 | 0 | 0 |
| intervention | 1h | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | 1h | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | 1h | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | 1h | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | 1h | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | 1h | validation | activation_top_own | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | global_top | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | matched_random | 210 | 210 | 0 | 0 |
| intervention | 1h | validation | saliency_top_own | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_0.5 | 14 | 14 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_1 | 14 | 14 | 0 | 0 |
| intervention | 1h | validation | selective_top_foreign | 210 | 210 | 0 | 0 |
| intervention | 1h | validation | selective_top_own | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | activation_top_own | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | global_top | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | matched_random | 210 | 210 | 0 | 0 |
| intervention | 1h | validation | saliency_top_own | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_0.5 | 14 | 14 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_1 | 14 | 14 | 0 | 0 |
| intervention | 1h | validation | selective_top_foreign | 210 | 210 | 0 | 0 |
| intervention | 1h | validation | selective_top_own | 70 | 70 | 0 | 0 |
| intervention | 1h | validation | activation_top_own | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | global_top | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | matched_random | 6 | 6 | 0 | 0 |
| intervention | 1h | validation | saliency_top_own | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_0.5 | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_1 | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | selective_top_foreign | 6 | 6 | 0 | 0 |
| intervention | 1h | validation | selective_top_own | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | activation_top_own | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | global_top | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | matched_random | 6 | 6 | 0 | 0 |
| intervention | 1h | validation | saliency_top_own | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_0.5 | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_1 | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | selective_top_foreign | 6 | 6 | 0 | 0 |
| intervention | 1h | validation | selective_top_own | 2 | 2 | 0 | 0 |
| intervention | 1h | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | 1h | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | 1h | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | 1h | validation | selective_top_own | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | 1h | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | 1h | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | 1h | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | 1h | validation | selective_top_own | 60 | 60 | 0 | 0 |
| virtual | 1h | test | all | 19 | 19 | 0 | 0 |
| virtual | 1h | test | class | 76 | 76 | 0 | 0 |
| virtual | 1h | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 1h | test | random | 57 | 57 | 0 | 0 |
| virtual | 1h | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 1h | test | weighted | 19 | 19 | 0 | 0 |
| virtual | 1h | test | all | 19 | 19 | 0 | 0 |
| virtual | 1h | test | class | 76 | 76 | 0 | 0 |
| virtual | 1h | test | random | 57 | 57 | 0 | 0 |
| virtual | 1h | test | weighted | 19 | 19 | 0 | 0 |
| virtual | 1h | test | all | 19 | 19 | 0 | 0 |
| virtual | 1h | test | class | 76 | 76 | 0 | 0 |
| virtual | 1h | test | random | 57 | 57 | 0 | 0 |
| virtual | 1h | test | weighted | 19 | 19 | 0 | 0 |
| virtual | 1h | test | all | 19 | 19 | 0 | 0 |
| virtual | 1h | test | class | 76 | 76 | 0 | 0 |
| virtual | 1h | test | random | 57 | 57 | 0 | 0 |
| virtual | 1h | test | weighted | 19 | 19 | 0 | 0 |
| virtual | 1h | test | all | 19 | 19 | 0 | 0 |
| virtual | 1h | test | class | 76 | 76 | 0 | 0 |
| virtual | 1h | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 1h | test | random | 57 | 57 | 0 | 0 |
| virtual | 1h | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 1h | test | weighted | 19 | 19 | 0 | 0 |
| virtual | 1h | test | all | 19 | 19 | 0 | 0 |
| virtual | 1h | test | class | 76 | 76 | 0 | 0 |
| virtual | 1h | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 1h | test | random | 57 | 57 | 0 | 0 |
| virtual | 1h | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 1h | test | weighted | 19 | 19 | 0 | 0 |
| virtual | 1h | test | all | 15 | 15 | 0 | 0 |
| virtual | 1h | test | class | 45 | 45 | 0 | 0 |
| virtual | 1h | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | test | random | 45 | 45 | 0 | 0 |
| virtual | 1h | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 1h | test | all | 15 | 15 | 0 | 0 |
| virtual | 1h | test | class | 45 | 45 | 0 | 0 |
| virtual | 1h | test | random | 45 | 45 | 0 | 0 |
| virtual | 1h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 1h | test | all | 15 | 15 | 0 | 0 |
| virtual | 1h | test | class | 45 | 45 | 0 | 0 |
| virtual | 1h | test | random | 45 | 45 | 0 | 0 |
| virtual | 1h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 1h | test | all | 15 | 15 | 0 | 0 |
| virtual | 1h | test | class | 45 | 45 | 0 | 0 |
| virtual | 1h | test | random | 45 | 45 | 0 | 0 |
| virtual | 1h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 1h | test | all | 15 | 15 | 0 | 0 |
| virtual | 1h | test | class | 45 | 45 | 0 | 0 |
| virtual | 1h | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | test | random | 45 | 45 | 0 | 0 |
| virtual | 1h | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 1h | test | all | 15 | 15 | 0 | 0 |
| virtual | 1h | test | class | 45 | 45 | 0 | 0 |
| virtual | 1h | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | test | random | 45 | 45 | 0 | 0 |
| virtual | 1h | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 1h | train | all | 27 | 27 | 0 | 0 |
| virtual | 1h | train | class | 108 | 108 | 0 | 0 |
| virtual | 1h | train | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 1h | train | random | 81 | 81 | 0 | 0 |
| virtual | 1h | train | small_step | 24 | 24 | 0 | 0 |
| virtual | 1h | train | weighted | 27 | 27 | 0 | 0 |
| virtual | 1h | train | all | 27 | 27 | 0 | 0 |
| virtual | 1h | train | class | 108 | 108 | 0 | 0 |
| virtual | 1h | train | random | 81 | 81 | 0 | 0 |
| virtual | 1h | train | weighted | 27 | 27 | 0 | 0 |
| virtual | 1h | train | all | 27 | 27 | 0 | 0 |
| virtual | 1h | train | class | 108 | 108 | 0 | 0 |
| virtual | 1h | train | random | 81 | 81 | 0 | 0 |
| virtual | 1h | train | weighted | 27 | 27 | 0 | 0 |
| virtual | 1h | train | all | 27 | 27 | 0 | 0 |
| virtual | 1h | train | class | 108 | 108 | 0 | 0 |
| virtual | 1h | train | random | 81 | 81 | 0 | 0 |
| virtual | 1h | train | weighted | 27 | 27 | 0 | 0 |
| virtual | 1h | train | all | 27 | 27 | 0 | 0 |
| virtual | 1h | train | class | 108 | 108 | 0 | 0 |
| virtual | 1h | train | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 1h | train | random | 81 | 81 | 0 | 0 |
| virtual | 1h | train | small_step | 24 | 24 | 0 | 0 |
| virtual | 1h | train | weighted | 27 | 27 | 0 | 0 |
| virtual | 1h | train | all | 27 | 27 | 0 | 0 |
| virtual | 1h | train | class | 108 | 108 | 0 | 0 |
| virtual | 1h | train | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 1h | train | random | 81 | 81 | 0 | 0 |
| virtual | 1h | train | small_step | 24 | 24 | 0 | 0 |
| virtual | 1h | train | weighted | 27 | 27 | 0 | 0 |
| virtual | 1h | train | all | 24 | 24 | 0 | 0 |
| virtual | 1h | train | class | 72 | 72 | 0 | 0 |
| virtual | 1h | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | train | random | 72 | 72 | 0 | 0 |
| virtual | 1h | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 1h | train | all | 24 | 24 | 0 | 0 |
| virtual | 1h | train | class | 72 | 72 | 0 | 0 |
| virtual | 1h | train | random | 72 | 72 | 0 | 0 |
| virtual | 1h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 1h | train | all | 24 | 24 | 0 | 0 |
| virtual | 1h | train | class | 72 | 72 | 0 | 0 |
| virtual | 1h | train | random | 72 | 72 | 0 | 0 |
| virtual | 1h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 1h | train | all | 24 | 24 | 0 | 0 |
| virtual | 1h | train | class | 72 | 72 | 0 | 0 |
| virtual | 1h | train | random | 72 | 72 | 0 | 0 |
| virtual | 1h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 1h | train | all | 24 | 24 | 0 | 0 |
| virtual | 1h | train | class | 72 | 72 | 0 | 0 |
| virtual | 1h | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | train | random | 72 | 72 | 0 | 0 |
| virtual | 1h | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 1h | train | all | 24 | 24 | 0 | 0 |
| virtual | 1h | train | class | 72 | 72 | 0 | 0 |
| virtual | 1h | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | train | random | 72 | 72 | 0 | 0 |
| virtual | 1h | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 1h | validation | all | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | class | 56 | 56 | 0 | 0 |
| virtual | 1h | validation | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 1h | validation | random | 42 | 42 | 0 | 0 |
| virtual | 1h | validation | small_step | 18 | 18 | 0 | 0 |
| virtual | 1h | validation | weighted | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | all | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | class | 56 | 56 | 0 | 0 |
| virtual | 1h | validation | random | 42 | 42 | 0 | 0 |
| virtual | 1h | validation | weighted | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | all | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | class | 56 | 56 | 0 | 0 |
| virtual | 1h | validation | random | 42 | 42 | 0 | 0 |
| virtual | 1h | validation | weighted | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | all | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | class | 56 | 56 | 0 | 0 |
| virtual | 1h | validation | random | 42 | 42 | 0 | 0 |
| virtual | 1h | validation | weighted | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | all | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | class | 56 | 56 | 0 | 0 |
| virtual | 1h | validation | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 1h | validation | random | 42 | 42 | 0 | 0 |
| virtual | 1h | validation | small_step | 18 | 18 | 0 | 0 |
| virtual | 1h | validation | weighted | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | all | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | class | 56 | 56 | 0 | 0 |
| virtual | 1h | validation | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 1h | validation | random | 42 | 42 | 0 | 0 |
| virtual | 1h | validation | small_step | 18 | 18 | 0 | 0 |
| virtual | 1h | validation | weighted | 14 | 14 | 0 | 0 |
| virtual | 1h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 1h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 1h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 1h | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 1h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 1h |  | gate | 0 | 0 | 0 | 0 |
| virtual | 1h |  | value | 0 | 0 | 0 | 0 |
| virtual | 1h |  | out | 0 | 0 | 0 | 0 |
| virtual | 1h |  | selective_channels | 0 | 0 | 0 | 0 |
| activation | 2h | test | forward | 200 | 200 | 0 | 0 |
| activation | 2h | train | forward | 168 | 168 | 0 | 0 |
| activation | 2h | validation | forward | 160 | 160 | 0 | 0 |
| gradient | 2h | test | backward | 20 | 20 | 0 | 0 |
| gradient | 2h | test | backward | 20 | 20 | 0 | 0 |
| gradient | 2h | train | backward | 168 | 168 | 0 | 0 |
| gradient | 2h | train | backward | 168 | 168 | 0 | 0 |
| gradient | 2h | validation | backward | 16 | 16 | 0 | 0 |
| gradient | 2h | validation | backward | 16 | 16 | 0 | 0 |
| gradient | 2h | test | saliency | 20 | 20 | 0 | 0 |
| gradient | 2h | test | saliency | 20 | 20 | 0 | 0 |
| gradient | 2h | train | saliency | 168 | 168 | 0 | 0 |
| gradient | 2h | train | saliency | 168 | 168 | 0 | 0 |
| gradient | 2h | validation | saliency | 16 | 16 | 0 | 0 |
| gradient | 2h | validation | saliency | 16 | 16 | 0 | 0 |
| intervention | 2h | test | activation_top_own | 100 | 100 | 0 | 0 |
| intervention | 2h | test | global_top | 100 | 100 | 0 | 0 |
| intervention | 2h | test | matched_random | 300 | 300 | 0 | 0 |
| intervention | 2h | test | saliency_top_own | 100 | 100 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_0.5 | 20 | 20 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_1 | 20 | 20 | 0 | 0 |
| intervention | 2h | test | selective_top_foreign | 300 | 300 | 0 | 0 |
| intervention | 2h | test | selective_top_own | 100 | 100 | 0 | 0 |
| intervention | 2h | test | activation_top_own | 100 | 100 | 0 | 0 |
| intervention | 2h | test | global_top | 100 | 100 | 0 | 0 |
| intervention | 2h | test | matched_random | 300 | 300 | 0 | 0 |
| intervention | 2h | test | saliency_top_own | 100 | 100 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_0.5 | 20 | 20 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_1 | 20 | 20 | 0 | 0 |
| intervention | 2h | test | selective_top_foreign | 300 | 300 | 0 | 0 |
| intervention | 2h | test | selective_top_own | 100 | 100 | 0 | 0 |
| intervention | 2h | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 2h | test | global_top | 75 | 75 | 0 | 0 |
| intervention | 2h | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | 2h | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 2h | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | 2h | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 2h | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | 2h | test | global_top | 75 | 75 | 0 | 0 |
| intervention | 2h | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | 2h | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | 2h | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | 2h | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | 2h | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | 2h | train | activation_top_own | 29 | 29 | 0 | 0 |
| intervention | 2h | train | global_top | 29 | 29 | 0 | 0 |
| intervention | 2h | train | matched_random | 87 | 87 | 0 | 0 |
| intervention | 2h | train | saliency_top_own | 29 | 29 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_0.5 | 29 | 29 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_1 | 29 | 29 | 0 | 0 |
| intervention | 2h | train | selective_top_foreign | 87 | 87 | 0 | 0 |
| intervention | 2h | train | selective_top_own | 29 | 29 | 0 | 0 |
| intervention | 2h | train | activation_top_own | 29 | 29 | 0 | 0 |
| intervention | 2h | train | global_top | 29 | 29 | 0 | 0 |
| intervention | 2h | train | matched_random | 87 | 87 | 0 | 0 |
| intervention | 2h | train | saliency_top_own | 29 | 29 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_0.5 | 29 | 29 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_1 | 29 | 29 | 0 | 0 |
| intervention | 2h | train | selective_top_foreign | 87 | 87 | 0 | 0 |
| intervention | 2h | train | selective_top_own | 29 | 29 | 0 | 0 |
| intervention | 2h | train | activation_top_own | 3 | 3 | 0 | 0 |
| intervention | 2h | train | global_top | 3 | 3 | 0 | 0 |
| intervention | 2h | train | matched_random | 9 | 9 | 0 | 0 |
| intervention | 2h | train | saliency_top_own | 3 | 3 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_0.5 | 3 | 3 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_1 | 3 | 3 | 0 | 0 |
| intervention | 2h | train | selective_top_foreign | 9 | 9 | 0 | 0 |
| intervention | 2h | train | selective_top_own | 3 | 3 | 0 | 0 |
| intervention | 2h | train | activation_top_own | 3 | 3 | 0 | 0 |
| intervention | 2h | train | global_top | 3 | 3 | 0 | 0 |
| intervention | 2h | train | matched_random | 9 | 9 | 0 | 0 |
| intervention | 2h | train | saliency_top_own | 3 | 3 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_0.5 | 3 | 3 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_1 | 3 | 3 | 0 | 0 |
| intervention | 2h | train | selective_top_foreign | 9 | 9 | 0 | 0 |
| intervention | 2h | train | selective_top_own | 3 | 3 | 0 | 0 |
| intervention | 2h | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | 2h | train | global_top | 24 | 24 | 0 | 0 |
| intervention | 2h | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | 2h | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | 2h | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | 2h | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | 2h | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | 2h | train | global_top | 24 | 24 | 0 | 0 |
| intervention | 2h | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | 2h | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | 2h | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | 2h | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | 2h | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | 2h | validation | activation_top_own | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | global_top | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | matched_random | 240 | 240 | 0 | 0 |
| intervention | 2h | validation | saliency_top_own | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_0.5 | 16 | 16 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_1 | 16 | 16 | 0 | 0 |
| intervention | 2h | validation | selective_top_foreign | 240 | 240 | 0 | 0 |
| intervention | 2h | validation | selective_top_own | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | activation_top_own | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | global_top | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | matched_random | 240 | 240 | 0 | 0 |
| intervention | 2h | validation | saliency_top_own | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_0.5 | 16 | 16 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_1 | 16 | 16 | 0 | 0 |
| intervention | 2h | validation | selective_top_foreign | 240 | 240 | 0 | 0 |
| intervention | 2h | validation | selective_top_own | 80 | 80 | 0 | 0 |
| intervention | 2h | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | 2h | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | 2h | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | 2h | validation | selective_top_own | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | 2h | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | 2h | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | 2h | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | 2h | validation | selective_top_own | 60 | 60 | 0 | 0 |
| virtual | 2h | test | all | 20 | 20 | 0 | 0 |
| virtual | 2h | test | class | 80 | 80 | 0 | 0 |
| virtual | 2h | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 2h | test | random | 60 | 60 | 0 | 0 |
| virtual | 2h | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 2h | test | weighted | 20 | 20 | 0 | 0 |
| virtual | 2h | test | all | 20 | 20 | 0 | 0 |
| virtual | 2h | test | class | 80 | 80 | 0 | 0 |
| virtual | 2h | test | random | 60 | 60 | 0 | 0 |
| virtual | 2h | test | weighted | 20 | 20 | 0 | 0 |
| virtual | 2h | test | all | 20 | 20 | 0 | 0 |
| virtual | 2h | test | class | 80 | 80 | 0 | 0 |
| virtual | 2h | test | random | 60 | 60 | 0 | 0 |
| virtual | 2h | test | weighted | 20 | 20 | 0 | 0 |
| virtual | 2h | test | all | 20 | 20 | 0 | 0 |
| virtual | 2h | test | class | 80 | 80 | 0 | 0 |
| virtual | 2h | test | random | 60 | 60 | 0 | 0 |
| virtual | 2h | test | weighted | 20 | 20 | 0 | 0 |
| virtual | 2h | test | all | 20 | 20 | 0 | 0 |
| virtual | 2h | test | class | 80 | 80 | 0 | 0 |
| virtual | 2h | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 2h | test | random | 60 | 60 | 0 | 0 |
| virtual | 2h | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 2h | test | weighted | 20 | 20 | 0 | 0 |
| virtual | 2h | test | all | 20 | 20 | 0 | 0 |
| virtual | 2h | test | class | 80 | 80 | 0 | 0 |
| virtual | 2h | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 2h | test | random | 60 | 60 | 0 | 0 |
| virtual | 2h | test | small_step | 24 | 24 | 0 | 0 |
| virtual | 2h | test | weighted | 20 | 20 | 0 | 0 |
| virtual | 2h | test | all | 15 | 15 | 0 | 0 |
| virtual | 2h | test | class | 45 | 45 | 0 | 0 |
| virtual | 2h | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | test | random | 45 | 45 | 0 | 0 |
| virtual | 2h | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 2h | test | all | 15 | 15 | 0 | 0 |
| virtual | 2h | test | class | 45 | 45 | 0 | 0 |
| virtual | 2h | test | random | 45 | 45 | 0 | 0 |
| virtual | 2h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 2h | test | all | 15 | 15 | 0 | 0 |
| virtual | 2h | test | class | 45 | 45 | 0 | 0 |
| virtual | 2h | test | random | 45 | 45 | 0 | 0 |
| virtual | 2h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 2h | test | all | 15 | 15 | 0 | 0 |
| virtual | 2h | test | class | 45 | 45 | 0 | 0 |
| virtual | 2h | test | random | 45 | 45 | 0 | 0 |
| virtual | 2h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 2h | test | all | 15 | 15 | 0 | 0 |
| virtual | 2h | test | class | 45 | 45 | 0 | 0 |
| virtual | 2h | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | test | random | 45 | 45 | 0 | 0 |
| virtual | 2h | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 2h | test | all | 15 | 15 | 0 | 0 |
| virtual | 2h | test | class | 45 | 45 | 0 | 0 |
| virtual | 2h | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | test | random | 45 | 45 | 0 | 0 |
| virtual | 2h | test | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | test | weighted | 15 | 15 | 0 | 0 |
| virtual | 2h | train | all | 29 | 29 | 0 | 0 |
| virtual | 2h | train | class | 116 | 116 | 0 | 0 |
| virtual | 2h | train | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 2h | train | random | 87 | 87 | 0 | 0 |
| virtual | 2h | train | small_step | 18 | 18 | 0 | 0 |
| virtual | 2h | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 2h | train | all | 29 | 29 | 0 | 0 |
| virtual | 2h | train | class | 116 | 116 | 0 | 0 |
| virtual | 2h | train | random | 87 | 87 | 0 | 0 |
| virtual | 2h | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 2h | train | all | 29 | 29 | 0 | 0 |
| virtual | 2h | train | class | 116 | 116 | 0 | 0 |
| virtual | 2h | train | random | 87 | 87 | 0 | 0 |
| virtual | 2h | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 2h | train | all | 29 | 29 | 0 | 0 |
| virtual | 2h | train | class | 116 | 116 | 0 | 0 |
| virtual | 2h | train | random | 87 | 87 | 0 | 0 |
| virtual | 2h | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 2h | train | all | 29 | 29 | 0 | 0 |
| virtual | 2h | train | class | 116 | 116 | 0 | 0 |
| virtual | 2h | train | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 2h | train | random | 87 | 87 | 0 | 0 |
| virtual | 2h | train | small_step | 18 | 18 | 0 | 0 |
| virtual | 2h | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 2h | train | all | 29 | 29 | 0 | 0 |
| virtual | 2h | train | class | 116 | 116 | 0 | 0 |
| virtual | 2h | train | plus_rho | 18 | 18 | 0 | 0 |
| virtual | 2h | train | random | 87 | 87 | 0 | 0 |
| virtual | 2h | train | small_step | 18 | 18 | 0 | 0 |
| virtual | 2h | train | weighted | 29 | 29 | 0 | 0 |
| virtual | 2h | train | all | 24 | 24 | 0 | 0 |
| virtual | 2h | train | class | 72 | 72 | 0 | 0 |
| virtual | 2h | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | train | random | 72 | 72 | 0 | 0 |
| virtual | 2h | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 2h | train | all | 24 | 24 | 0 | 0 |
| virtual | 2h | train | class | 72 | 72 | 0 | 0 |
| virtual | 2h | train | random | 72 | 72 | 0 | 0 |
| virtual | 2h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 2h | train | all | 24 | 24 | 0 | 0 |
| virtual | 2h | train | class | 72 | 72 | 0 | 0 |
| virtual | 2h | train | random | 72 | 72 | 0 | 0 |
| virtual | 2h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 2h | train | all | 24 | 24 | 0 | 0 |
| virtual | 2h | train | class | 72 | 72 | 0 | 0 |
| virtual | 2h | train | random | 72 | 72 | 0 | 0 |
| virtual | 2h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 2h | train | all | 24 | 24 | 0 | 0 |
| virtual | 2h | train | class | 72 | 72 | 0 | 0 |
| virtual | 2h | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | train | random | 72 | 72 | 0 | 0 |
| virtual | 2h | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 2h | train | all | 24 | 24 | 0 | 0 |
| virtual | 2h | train | class | 72 | 72 | 0 | 0 |
| virtual | 2h | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | train | random | 72 | 72 | 0 | 0 |
| virtual | 2h | train | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | train | weighted | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | all | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | class | 64 | 64 | 0 | 0 |
| virtual | 2h | validation | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | random | 48 | 48 | 0 | 0 |
| virtual | 2h | validation | small_step | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | all | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | class | 64 | 64 | 0 | 0 |
| virtual | 2h | validation | random | 48 | 48 | 0 | 0 |
| virtual | 2h | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | all | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | class | 64 | 64 | 0 | 0 |
| virtual | 2h | validation | random | 48 | 48 | 0 | 0 |
| virtual | 2h | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | all | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | class | 64 | 64 | 0 | 0 |
| virtual | 2h | validation | random | 48 | 48 | 0 | 0 |
| virtual | 2h | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | all | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | class | 64 | 64 | 0 | 0 |
| virtual | 2h | validation | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | random | 48 | 48 | 0 | 0 |
| virtual | 2h | validation | small_step | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | all | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | class | 64 | 64 | 0 | 0 |
| virtual | 2h | validation | plus_rho | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | random | 48 | 48 | 0 | 0 |
| virtual | 2h | validation | small_step | 24 | 24 | 0 | 0 |
| virtual | 2h | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | 2h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | all | 12 | 12 | 0 | 0 |
| virtual | 2h | validation | class | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | 2h | validation | random | 36 | 36 | 0 | 0 |
| virtual | 2h | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | 2h | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | 2h |  | gate | 0 | 0 | 0 | 0 |
| virtual | 2h |  | value | 0 | 0 | 0 | 0 |
| virtual | 2h |  | out | 0 | 0 | 0 | 0 |
| virtual | 2h |  | selective_channels | 0 | 0 | 0 | 0 |
| activation | day | test | forward | 200 | 200 | 0 | 0 |
| activation | day | train | forward | 161 | 161 | 0 | 0 |
| activation | day | validation | forward | 160 | 160 | 0 | 0 |
| gradient | day | test | backward | 20 | 20 | 0 | 0 |
| gradient | day | test | backward | 20 | 20 | 0 | 0 |
| gradient | day | train | backward | 161 | 161 | 0 | 0 |
| gradient | day | train | backward | 161 | 161 | 0 | 0 |
| gradient | day | validation | backward | 16 | 16 | 0 | 0 |
| gradient | day | validation | backward | 16 | 16 | 0 | 0 |
| gradient | day | test | saliency | 20 | 20 | 0 | 0 |
| gradient | day | test | saliency | 20 | 20 | 0 | 0 |
| gradient | day | train | saliency | 161 | 161 | 0 | 0 |
| gradient | day | train | saliency | 161 | 161 | 0 | 0 |
| gradient | day | validation | saliency | 16 | 16 | 0 | 0 |
| gradient | day | validation | saliency | 16 | 16 | 0 | 0 |
| intervention | day | test | activation_top_own | 100 | 100 | 0 | 0 |
| intervention | day | test | global_top | 100 | 100 | 0 | 0 |
| intervention | day | test | matched_random | 300 | 300 | 0 | 0 |
| intervention | day | test | saliency_top_own | 100 | 100 | 0 | 0 |
| intervention | day | test | selective_top_alpha_0.5 | 20 | 20 | 0 | 0 |
| intervention | day | test | selective_top_alpha_1 | 20 | 20 | 0 | 0 |
| intervention | day | test | selective_top_foreign | 300 | 300 | 0 | 0 |
| intervention | day | test | selective_top_own | 100 | 100 | 0 | 0 |
| intervention | day | test | activation_top_own | 100 | 100 | 0 | 0 |
| intervention | day | test | global_top | 100 | 100 | 0 | 0 |
| intervention | day | test | matched_random | 300 | 300 | 0 | 0 |
| intervention | day | test | saliency_top_own | 100 | 100 | 0 | 0 |
| intervention | day | test | selective_top_alpha_0.5 | 20 | 20 | 0 | 0 |
| intervention | day | test | selective_top_alpha_1 | 20 | 20 | 0 | 0 |
| intervention | day | test | selective_top_foreign | 300 | 300 | 0 | 0 |
| intervention | day | test | selective_top_own | 100 | 100 | 0 | 0 |
| intervention | day | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | day | test | global_top | 75 | 75 | 0 | 0 |
| intervention | day | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | day | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | day | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | day | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | day | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | day | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | day | test | activation_top_own | 75 | 75 | 0 | 0 |
| intervention | day | test | global_top | 75 | 75 | 0 | 0 |
| intervention | day | test | matched_random | 225 | 225 | 0 | 0 |
| intervention | day | test | saliency_top_own | 75 | 75 | 0 | 0 |
| intervention | day | test | selective_top_alpha_0.5 | 15 | 15 | 0 | 0 |
| intervention | day | test | selective_top_alpha_1 | 15 | 15 | 0 | 0 |
| intervention | day | test | selective_top_foreign | 150 | 150 | 0 | 0 |
| intervention | day | test | selective_top_own | 75 | 75 | 0 | 0 |
| intervention | day | train | activation_top_own | 31 | 31 | 0 | 0 |
| intervention | day | train | global_top | 31 | 31 | 0 | 0 |
| intervention | day | train | matched_random | 93 | 93 | 0 | 0 |
| intervention | day | train | saliency_top_own | 31 | 31 | 0 | 0 |
| intervention | day | train | selective_top_alpha_0.5 | 31 | 31 | 0 | 0 |
| intervention | day | train | selective_top_alpha_1 | 31 | 31 | 0 | 0 |
| intervention | day | train | selective_top_foreign | 93 | 93 | 0 | 0 |
| intervention | day | train | selective_top_own | 31 | 31 | 0 | 0 |
| intervention | day | train | activation_top_own | 31 | 31 | 0 | 0 |
| intervention | day | train | global_top | 31 | 31 | 0 | 0 |
| intervention | day | train | matched_random | 93 | 93 | 0 | 0 |
| intervention | day | train | saliency_top_own | 31 | 31 | 0 | 0 |
| intervention | day | train | selective_top_alpha_0.5 | 31 | 31 | 0 | 0 |
| intervention | day | train | selective_top_alpha_1 | 31 | 31 | 0 | 0 |
| intervention | day | train | selective_top_foreign | 93 | 93 | 0 | 0 |
| intervention | day | train | selective_top_own | 31 | 31 | 0 | 0 |
| intervention | day | train | activation_top_own | 1 | 1 | 0 | 0 |
| intervention | day | train | global_top | 1 | 1 | 0 | 0 |
| intervention | day | train | matched_random | 3 | 3 | 0 | 0 |
| intervention | day | train | saliency_top_own | 1 | 1 | 0 | 0 |
| intervention | day | train | selective_top_alpha_0.5 | 1 | 1 | 0 | 0 |
| intervention | day | train | selective_top_alpha_1 | 1 | 1 | 0 | 0 |
| intervention | day | train | selective_top_foreign | 3 | 3 | 0 | 0 |
| intervention | day | train | selective_top_own | 1 | 1 | 0 | 0 |
| intervention | day | train | activation_top_own | 1 | 1 | 0 | 0 |
| intervention | day | train | global_top | 1 | 1 | 0 | 0 |
| intervention | day | train | matched_random | 3 | 3 | 0 | 0 |
| intervention | day | train | saliency_top_own | 1 | 1 | 0 | 0 |
| intervention | day | train | selective_top_alpha_0.5 | 1 | 1 | 0 | 0 |
| intervention | day | train | selective_top_alpha_1 | 1 | 1 | 0 | 0 |
| intervention | day | train | selective_top_foreign | 3 | 3 | 0 | 0 |
| intervention | day | train | selective_top_own | 1 | 1 | 0 | 0 |
| intervention | day | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | day | train | global_top | 24 | 24 | 0 | 0 |
| intervention | day | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | day | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | day | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | day | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | day | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | day | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | day | train | activation_top_own | 24 | 24 | 0 | 0 |
| intervention | day | train | global_top | 24 | 24 | 0 | 0 |
| intervention | day | train | matched_random | 72 | 72 | 0 | 0 |
| intervention | day | train | saliency_top_own | 24 | 24 | 0 | 0 |
| intervention | day | train | selective_top_alpha_0.5 | 24 | 24 | 0 | 0 |
| intervention | day | train | selective_top_alpha_1 | 24 | 24 | 0 | 0 |
| intervention | day | train | selective_top_foreign | 48 | 48 | 0 | 0 |
| intervention | day | train | selective_top_own | 24 | 24 | 0 | 0 |
| intervention | day | validation | activation_top_own | 80 | 80 | 0 | 0 |
| intervention | day | validation | global_top | 80 | 80 | 0 | 0 |
| intervention | day | validation | matched_random | 240 | 240 | 0 | 0 |
| intervention | day | validation | saliency_top_own | 80 | 80 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_0.5 | 16 | 16 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_1 | 16 | 16 | 0 | 0 |
| intervention | day | validation | selective_top_foreign | 240 | 240 | 0 | 0 |
| intervention | day | validation | selective_top_own | 80 | 80 | 0 | 0 |
| intervention | day | validation | activation_top_own | 80 | 80 | 0 | 0 |
| intervention | day | validation | global_top | 80 | 80 | 0 | 0 |
| intervention | day | validation | matched_random | 240 | 240 | 0 | 0 |
| intervention | day | validation | saliency_top_own | 80 | 80 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_0.5 | 16 | 16 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_1 | 16 | 16 | 0 | 0 |
| intervention | day | validation | selective_top_foreign | 240 | 240 | 0 | 0 |
| intervention | day | validation | selective_top_own | 80 | 80 | 0 | 0 |
| intervention | day | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | day | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | day | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | day | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | day | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | day | validation | selective_top_own | 60 | 60 | 0 | 0 |
| intervention | day | validation | activation_top_own | 60 | 60 | 0 | 0 |
| intervention | day | validation | global_top | 60 | 60 | 0 | 0 |
| intervention | day | validation | matched_random | 180 | 180 | 0 | 0 |
| intervention | day | validation | saliency_top_own | 60 | 60 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_0.5 | 12 | 12 | 0 | 0 |
| intervention | day | validation | selective_top_alpha_1 | 12 | 12 | 0 | 0 |
| intervention | day | validation | selective_top_foreign | 120 | 120 | 0 | 0 |
| intervention | day | validation | selective_top_own | 60 | 60 | 0 | 0 |
| virtual | day | test | all | 20 | 20 | 0 | 0 |
| virtual | day | test | class | 80 | 80 | 0 | 0 |
| virtual | day | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | test | random | 60 | 60 | 0 | 0 |
| virtual | day | test | small_step | 24 | 24 | 0 | 0 |
| virtual | day | test | weighted | 20 | 20 | 0 | 0 |
| virtual | day | test | all | 20 | 20 | 0 | 0 |
| virtual | day | test | class | 80 | 80 | 0 | 0 |
| virtual | day | test | random | 60 | 60 | 0 | 0 |
| virtual | day | test | weighted | 20 | 20 | 0 | 0 |
| virtual | day | test | all | 20 | 20 | 0 | 0 |
| virtual | day | test | class | 80 | 80 | 0 | 0 |
| virtual | day | test | random | 60 | 60 | 0 | 0 |
| virtual | day | test | weighted | 20 | 20 | 0 | 0 |
| virtual | day | test | all | 20 | 20 | 0 | 0 |
| virtual | day | test | class | 80 | 80 | 0 | 0 |
| virtual | day | test | random | 60 | 60 | 0 | 0 |
| virtual | day | test | weighted | 20 | 20 | 0 | 0 |
| virtual | day | test | all | 20 | 20 | 0 | 0 |
| virtual | day | test | class | 80 | 80 | 0 | 0 |
| virtual | day | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | test | random | 60 | 60 | 0 | 0 |
| virtual | day | test | small_step | 24 | 24 | 0 | 0 |
| virtual | day | test | weighted | 20 | 20 | 0 | 0 |
| virtual | day | test | all | 20 | 20 | 0 | 0 |
| virtual | day | test | class | 80 | 80 | 0 | 0 |
| virtual | day | test | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | test | random | 60 | 60 | 0 | 0 |
| virtual | day | test | small_step | 24 | 24 | 0 | 0 |
| virtual | day | test | weighted | 20 | 20 | 0 | 0 |
| virtual | day | test | all | 15 | 15 | 0 | 0 |
| virtual | day | test | class | 45 | 45 | 0 | 0 |
| virtual | day | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | test | random | 45 | 45 | 0 | 0 |
| virtual | day | test | small_step | 15 | 15 | 0 | 0 |
| virtual | day | test | weighted | 15 | 15 | 0 | 0 |
| virtual | day | test | all | 15 | 15 | 0 | 0 |
| virtual | day | test | class | 45 | 45 | 0 | 0 |
| virtual | day | test | random | 45 | 45 | 0 | 0 |
| virtual | day | test | weighted | 15 | 15 | 0 | 0 |
| virtual | day | test | all | 15 | 15 | 0 | 0 |
| virtual | day | test | class | 45 | 45 | 0 | 0 |
| virtual | day | test | random | 45 | 45 | 0 | 0 |
| virtual | day | test | weighted | 15 | 15 | 0 | 0 |
| virtual | day | test | all | 15 | 15 | 0 | 0 |
| virtual | day | test | class | 45 | 45 | 0 | 0 |
| virtual | day | test | random | 45 | 45 | 0 | 0 |
| virtual | day | test | weighted | 15 | 15 | 0 | 0 |
| virtual | day | test | all | 15 | 15 | 0 | 0 |
| virtual | day | test | class | 45 | 45 | 0 | 0 |
| virtual | day | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | test | random | 45 | 45 | 0 | 0 |
| virtual | day | test | small_step | 15 | 15 | 0 | 0 |
| virtual | day | test | weighted | 15 | 15 | 0 | 0 |
| virtual | day | test | all | 15 | 15 | 0 | 0 |
| virtual | day | test | class | 45 | 45 | 0 | 0 |
| virtual | day | test | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | test | random | 45 | 45 | 0 | 0 |
| virtual | day | test | small_step | 15 | 15 | 0 | 0 |
| virtual | day | test | weighted | 15 | 15 | 0 | 0 |
| virtual | day | train | all | 31 | 31 | 0 | 0 |
| virtual | day | train | class | 124 | 124 | 0 | 0 |
| virtual | day | train | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | train | random | 93 | 93 | 0 | 0 |
| virtual | day | train | small_step | 24 | 24 | 0 | 0 |
| virtual | day | train | weighted | 31 | 31 | 0 | 0 |
| virtual | day | train | all | 31 | 31 | 0 | 0 |
| virtual | day | train | class | 124 | 124 | 0 | 0 |
| virtual | day | train | random | 93 | 93 | 0 | 0 |
| virtual | day | train | weighted | 31 | 31 | 0 | 0 |
| virtual | day | train | all | 31 | 31 | 0 | 0 |
| virtual | day | train | class | 124 | 124 | 0 | 0 |
| virtual | day | train | random | 93 | 93 | 0 | 0 |
| virtual | day | train | weighted | 31 | 31 | 0 | 0 |
| virtual | day | train | all | 31 | 31 | 0 | 0 |
| virtual | day | train | class | 124 | 124 | 0 | 0 |
| virtual | day | train | random | 93 | 93 | 0 | 0 |
| virtual | day | train | weighted | 31 | 31 | 0 | 0 |
| virtual | day | train | all | 31 | 31 | 0 | 0 |
| virtual | day | train | class | 124 | 124 | 0 | 0 |
| virtual | day | train | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | train | random | 93 | 93 | 0 | 0 |
| virtual | day | train | small_step | 24 | 24 | 0 | 0 |
| virtual | day | train | weighted | 31 | 31 | 0 | 0 |
| virtual | day | train | all | 31 | 31 | 0 | 0 |
| virtual | day | train | class | 124 | 124 | 0 | 0 |
| virtual | day | train | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | train | random | 93 | 93 | 0 | 0 |
| virtual | day | train | small_step | 24 | 24 | 0 | 0 |
| virtual | day | train | weighted | 31 | 31 | 0 | 0 |
| virtual | day | train | all | 24 | 24 | 0 | 0 |
| virtual | day | train | class | 72 | 72 | 0 | 0 |
| virtual | day | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | train | random | 72 | 72 | 0 | 0 |
| virtual | day | train | small_step | 15 | 15 | 0 | 0 |
| virtual | day | train | weighted | 24 | 24 | 0 | 0 |
| virtual | day | train | all | 24 | 24 | 0 | 0 |
| virtual | day | train | class | 72 | 72 | 0 | 0 |
| virtual | day | train | random | 72 | 72 | 0 | 0 |
| virtual | day | train | weighted | 24 | 24 | 0 | 0 |
| virtual | day | train | all | 24 | 24 | 0 | 0 |
| virtual | day | train | class | 72 | 72 | 0 | 0 |
| virtual | day | train | random | 72 | 72 | 0 | 0 |
| virtual | day | train | weighted | 24 | 24 | 0 | 0 |
| virtual | day | train | all | 24 | 24 | 0 | 0 |
| virtual | day | train | class | 72 | 72 | 0 | 0 |
| virtual | day | train | random | 72 | 72 | 0 | 0 |
| virtual | day | train | weighted | 24 | 24 | 0 | 0 |
| virtual | day | train | all | 24 | 24 | 0 | 0 |
| virtual | day | train | class | 72 | 72 | 0 | 0 |
| virtual | day | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | train | random | 72 | 72 | 0 | 0 |
| virtual | day | train | small_step | 15 | 15 | 0 | 0 |
| virtual | day | train | weighted | 24 | 24 | 0 | 0 |
| virtual | day | train | all | 24 | 24 | 0 | 0 |
| virtual | day | train | class | 72 | 72 | 0 | 0 |
| virtual | day | train | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | train | random | 72 | 72 | 0 | 0 |
| virtual | day | train | small_step | 15 | 15 | 0 | 0 |
| virtual | day | train | weighted | 24 | 24 | 0 | 0 |
| virtual | day | validation | all | 16 | 16 | 0 | 0 |
| virtual | day | validation | class | 64 | 64 | 0 | 0 |
| virtual | day | validation | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | validation | random | 48 | 48 | 0 | 0 |
| virtual | day | validation | small_step | 24 | 24 | 0 | 0 |
| virtual | day | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | day | validation | all | 16 | 16 | 0 | 0 |
| virtual | day | validation | class | 64 | 64 | 0 | 0 |
| virtual | day | validation | random | 48 | 48 | 0 | 0 |
| virtual | day | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | day | validation | all | 16 | 16 | 0 | 0 |
| virtual | day | validation | class | 64 | 64 | 0 | 0 |
| virtual | day | validation | random | 48 | 48 | 0 | 0 |
| virtual | day | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | day | validation | all | 16 | 16 | 0 | 0 |
| virtual | day | validation | class | 64 | 64 | 0 | 0 |
| virtual | day | validation | random | 48 | 48 | 0 | 0 |
| virtual | day | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | day | validation | all | 16 | 16 | 0 | 0 |
| virtual | day | validation | class | 64 | 64 | 0 | 0 |
| virtual | day | validation | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | validation | random | 48 | 48 | 0 | 0 |
| virtual | day | validation | small_step | 24 | 24 | 0 | 0 |
| virtual | day | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | day | validation | all | 16 | 16 | 0 | 0 |
| virtual | day | validation | class | 64 | 64 | 0 | 0 |
| virtual | day | validation | plus_rho | 24 | 24 | 0 | 0 |
| virtual | day | validation | random | 48 | 48 | 0 | 0 |
| virtual | day | validation | small_step | 24 | 24 | 0 | 0 |
| virtual | day | validation | weighted | 16 | 16 | 0 | 0 |
| virtual | day | validation | all | 12 | 12 | 0 | 0 |
| virtual | day | validation | class | 36 | 36 | 0 | 0 |
| virtual | day | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | validation | random | 36 | 36 | 0 | 0 |
| virtual | day | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | day | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | day | validation | all | 12 | 12 | 0 | 0 |
| virtual | day | validation | class | 36 | 36 | 0 | 0 |
| virtual | day | validation | random | 36 | 36 | 0 | 0 |
| virtual | day | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | day | validation | all | 12 | 12 | 0 | 0 |
| virtual | day | validation | class | 36 | 36 | 0 | 0 |
| virtual | day | validation | random | 36 | 36 | 0 | 0 |
| virtual | day | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | day | validation | all | 12 | 12 | 0 | 0 |
| virtual | day | validation | class | 36 | 36 | 0 | 0 |
| virtual | day | validation | random | 36 | 36 | 0 | 0 |
| virtual | day | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | day | validation | all | 12 | 12 | 0 | 0 |
| virtual | day | validation | class | 36 | 36 | 0 | 0 |
| virtual | day | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | validation | random | 36 | 36 | 0 | 0 |
| virtual | day | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | day | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | day | validation | all | 12 | 12 | 0 | 0 |
| virtual | day | validation | class | 36 | 36 | 0 | 0 |
| virtual | day | validation | plus_rho | 15 | 15 | 0 | 0 |
| virtual | day | validation | random | 36 | 36 | 0 | 0 |
| virtual | day | validation | small_step | 15 | 15 | 0 | 0 |
| virtual | day | validation | weighted | 12 | 12 | 0 | 0 |
| virtual | day |  | gate | 0 | 0 | 0 | 0 |
| virtual | day |  | value | 0 | 0 | 0 | 0 |
| virtual | day |  | out | 0 | 0 | 0 | 0 |
| virtual | day |  | selective_channels | 0 | 0 | 0 | 0 |

## QC

- 没有记录到缺项。

audit id `gpu1-base-ffn-functional-p5-p15`。

[查找本批原件和旧提交](../../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
