# 冻结时间表征 E 的空间注意力审计 r2

**COMPLETE**
分层窗口结果。各频率固定一个 model seed 42，五个 sampling seed 在日期内配对。审计覆盖训练 240 窗、验证 240 窗、测试 300 窗，不能外推为官方全窗口 MAE。
原生捕获、矩阵应用和求解次数按唯一证据计。r1 导入依据见 lineage.json 和 REUSE_RECEIPTS.json。rescore 只导入矩阵与中间量，重新执行后半段和评分。旧末步清零值排除。

- reused_from_r1　{"applications": 67440, "capture_windows": 480, "full_forward": 528, "native_head_matrices": 23040, "nmf_solves": 1680, "pcp_solves": 96, "suffix": 48, "tasks": 616}
- measured_in_r2　{"applications": 1707360, "capture_windows": 300, "full_forward": 300, "native_head_matrices": 14400, "nmf_solves": 0, "rescored_rows": 17148, "suffix": 91104, "svd_solves": 47520, "tasks": 752}
- total_evidence　{"applications": 1774800, "capture_windows": 780, "evaluation_t11": 2160, "evaluation_windows": 540, "full_forward": 828, "native_head_matrices": 37440, "nmf_solves": 1680, "pcp_solves": 96, "rescored_rows": 17148, "suffix": 91152, "svd_solves": 47520, "tasks": 1368, "windows": 780}

## 全历史四头联合替换

仅验证冻结的同频率、同预算主候选进入确认。日期内窗口等权，再按日期等权平均相对变化，正值表示变差。阈值为总体 1%，最差日、训练高流量层、末步快照零记录层各 2%。空窗或零基准使必需比例不可判定。
accuracy_supported 要求验证与测试两侧覆盖完整、数值与求解合格、精度达标。ACCURACY_ONLY_PASS 可包含 signed 近似。STRICT_SUPPORTED 还要求两侧均为合法概率、无回退、逐窗物理不恶化。严格低秩另需有效秩界和结构实现。COMPLETE 仅指证据齐备。

- 四频共同 accuracy_supported 共 3 项　svd_clip_row_8、svd_raw_128、uniform_centered_svd_8
- 四频共同 strict_supported 共 0 项　空集
- 四频共同 strict_low_rank_supported 共 0 项　空集

### 30min

测试原生 inflow MAE 为 3.253951。主候选 13 项，精度支持 7 项，严格支持 0 项。

NO_ELIGIBLE_CANDIDATE　nmf_stochastic

| candidate_id | mae | date_equal_relative_delta | worst_date_fraction | high_fraction | snapshot_zero_fraction_delta | legacy_inflow_zero_delta | solver_eligible | attention_probability_valid | physical_nonworsening | strict_low_rank_supported | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| key_group_average_64 | 4.31365 | 0.310004 | 0.537209 | 0.367361 | 0.123093 | 0.131673 | True | True | False | False | NOT_SUPPORTED |
| sample_pattern_pca_16 | 4.47298 | 0.356417 | 0.633065 | 0.427423 | 0.163521 | 0.169467 | True | False | False | False | NOT_SUPPORTED |
| shared_uv_64 | 4.04528 | 0.228854 | 0.428867 | 0.273775 | 0.0812903 | 0.0860724 | True | False | False | False | NOT_SUPPORTED |
| svd_clip_row_4 | 3.27406 | 0.00577932 | 0.0110377 | 0.00716879 | -2.15723e-05 | 0.00061328 | True | True | False | False | ACCURACY_ONLY_PASS |
| svd_clip_row_8 | 3.25115 | -0.00100509 | 0.00239117 | -0.000686037 | -0.00172051 | -0.00163324 | True | True | False | False | ACCURACY_ONLY_PASS |
| svd_raw_128 | 3.25396 | 1.74084e-06 | 2.8688e-06 | 2.42329e-06 | 4.73796e-07 | 1.30403e-06 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_raw_8 | 3.25264 | -0.000355659 | 0.00127371 | -0.000932566 | 0.00306862 | 0.00270253 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_32_32 | 3.25406 | 1.52545e-05 | 0.000197802 | 2.75036e-05 | -0.000155272 | -0.000141554 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_8_8 | 3.25274 | -0.000363622 | 0.0013381 | -0.00105496 | 0.00320368 | 0.00286296 | True | False | False | False | ACCURACY_ONLY_PASS |
| topk_renorm_256 | 3.39136 | 0.0494325 | 0.134648 | 0.0541008 | 0.0730591 | 0.06848 | True | True | False | False | NOT_SUPPORTED |
| topk_uniform_tail_256 | 3.40841 | 0.0477195 | 0.0622819 | 0.00607657 | 0.315053 | 0.284468 | True | True | False | False | NOT_SUPPORTED |
| two_sided_group_average_64 | 4.41788 | 0.342266 | 0.570438 | 0.402778 | 0.147447 | 0.151883 | True | True | False | False | NOT_SUPPORTED |
| uniform_centered_svd_8 | 3.25498 | 0.000235157 | 0.00250599 | -0.000184481 | 0.00043066 | 0.000360815 | True | False | False | False | ACCURACY_ONLY_PASS |

精度通过但严格条件缺失。以下原因包括验证侧和测试侧。

| candidate_id | reasons |
|---|---|
| svd_clip_row_4 | validation/physical_nonworsening，validation/rank_bound_valid，validation/structured，test/physical_nonworsening，test/rank_bound_valid，test/structured |
| svd_clip_row_8 | validation/physical_nonworsening，validation/rank_bound_valid，validation/structured，test/physical_nonworsening，test/rank_bound_valid，test/structured |
| svd_raw_128 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_raw_8 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_sparse_residual_32_32 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| svd_sparse_residual_8_8 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| uniform_centered_svd_8 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |

### 1h

测试原生 inflow MAE 为 3.185234。主候选 12 项，精度支持 6 项，严格支持 0 项。

NO_ELIGIBLE_CANDIDATE　nmf_stochastic

| candidate_id | mae | date_equal_relative_delta | worst_date_fraction | high_fraction | snapshot_zero_fraction_delta | legacy_inflow_zero_delta | solver_eligible | attention_probability_valid | physical_nonworsening | strict_low_rank_supported | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| key_group_average_64 | 4.47518 | 0.38939 | 0.705632 | 0.459285 | 0.176716 | 0.184609 | True | True | False | False | NOT_SUPPORTED |
| sample_pattern_pca_16 | 4.59818 | 0.426313 | 0.775769 | 0.511547 | 0.209856 | 0.216376 | True | False | False | False | NOT_SUPPORTED |
| shared_uv_64 | 4.18882 | 0.30011 | 0.578219 | 0.35797 | 0.147848 | 0.151196 | True | False | False | False | NOT_SUPPORTED |
| svd_clip_row_8 | 3.18666 | 0.000196861 | 0.00320319 | -0.000120693 | -0.00018553 | -0.000298934 | True | True | False | False | ACCURACY_ONLY_PASS |
| svd_raw_128 | 3.18524 | 2.01969e-06 | 7.14274e-06 | 3.32511e-06 | 2.31399e-06 | 1.59717e-06 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_raw_8 | 3.18654 | 0.000295477 | 0.00308121 | -8.17719e-05 | 0.00147808 | 0.00128729 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_16_8 | 3.18548 | 5.17829e-05 | 0.000289721 | -0.000171902 | 0.00152801 | 0.00135734 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_8_32 | 3.18713 | 0.000450995 | 0.00275815 | 8.28131e-05 | 0.00238979 | 0.00213745 | True | False | False | False | ACCURACY_ONLY_PASS |
| topk_renorm_256 | 3.27267 | 0.0312106 | 0.100005 | 0.0173526 | 0.0981212 | 0.0914293 | True | True | False | False | NOT_SUPPORTED |
| topk_uniform_tail_256 | 3.36912 | 0.0566957 | 0.0759279 | 0.029224 | 0.141389 | 0.133689 | True | True | False | False | NOT_SUPPORTED |
| two_sided_group_average_64 | 4.57257 | 0.420193 | 0.734566 | 0.495434 | 0.204679 | 0.208799 | True | True | False | False | NOT_SUPPORTED |
| uniform_centered_svd_8 | 3.18987 | 0.00112594 | 0.00422829 | 0.000510582 | 0.00271854 | 0.00260617 | True | False | False | False | ACCURACY_ONLY_PASS |

精度通过但严格条件缺失。以下原因包括验证侧和测试侧。

| candidate_id | reasons |
|---|---|
| svd_clip_row_8 | validation/physical_nonworsening，validation/rank_bound_valid，validation/structured，test/physical_nonworsening，test/rank_bound_valid，test/structured |
| svd_raw_128 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_raw_8 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_sparse_residual_16_8 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| svd_sparse_residual_8_32 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| uniform_centered_svd_8 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |

### 2h

测试原生 inflow MAE 为 3.135133。主候选 13 项，精度支持 7 项，严格支持 0 项。

NO_ELIGIBLE_CANDIDATE　nmf_stochastic

| candidate_id | mae | date_equal_relative_delta | worst_date_fraction | high_fraction | snapshot_zero_fraction_delta | legacy_inflow_zero_delta | solver_eligible | attention_probability_valid | physical_nonworsening | strict_low_rank_supported | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| key_group_average_64 | 4.08372 | 0.291559 | 0.446087 | 0.35079 | 0.11905 | 0.124275 | True | True | False | False | NOT_SUPPORTED |
| sample_pattern_pca_16 | 4.23946 | 0.335739 | 0.587828 | 0.399402 | 0.175769 | 0.178684 | True | False | False | False | NOT_SUPPORTED |
| shared_uv_64 | 3.76944 | 0.190435 | 0.39157 | 0.227643 | 0.0950471 | 0.0955389 | True | False | False | False | NOT_SUPPORTED |
| svd_clip_row_8 | 3.13502 | -8.50426e-07 | 0.000649444 | 0.000225501 | -0.00144008 | -0.00162499 | True | True | False | False | ACCURACY_ONLY_PASS |
| svd_raw_128 | 3.13513 | -2.51793e-07 | 6.90449e-06 | -4.75788e-07 | -6.73673e-06 | -5.92552e-06 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_raw_16 | 3.13464 | -9.2601e-05 | 0.000979842 | 1.60341e-05 | -0.00103795 | -0.000979248 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_16_8 | 3.13536 | 7.27044e-05 | 0.000491805 | 0.00021608 | -0.000939238 | -0.000845052 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_32_32 | 3.13518 | -1.17559e-05 | 0.000348543 | -3.16028e-05 | -2.61957e-06 | 2.0729e-05 | True | False | False | False | ACCURACY_ONLY_PASS |
| topk_renorm_256 | 3.20425 | 0.0229797 | 0.0572806 | 0.0138251 | 0.0766075 | 0.0708894 | True | True | False | False | NOT_SUPPORTED |
| topk_uniform_tail_256 | 3.31181 | 0.0559106 | 0.0658453 | 0.0298167 | 0.166506 | 0.153653 | True | True | False | False | NOT_SUPPORTED |
| two_sided_group_average_64 | 4.15811 | 0.315554 | 0.464563 | 0.378581 | 0.134217 | 0.136595 | True | True | False | False | NOT_SUPPORTED |
| uniform_centered_svd_128 | 3.13513 | 1.59496e-07 | 7.23949e-06 | 6.29864e-07 | -4.69125e-06 | -4.14107e-06 | True | False | False | False | ACCURACY_ONLY_PASS |
| uniform_centered_svd_8 | 3.13525 | -2.07498e-06 | 0.000789323 | -0.000231941 | 0.000740142 | 0.000709987 | True | False | False | False | ACCURACY_ONLY_PASS |

精度通过但严格条件缺失。以下原因包括验证侧和测试侧。

| candidate_id | reasons |
|---|---|
| svd_clip_row_8 | validation/physical_nonworsening，validation/rank_bound_valid，validation/structured，test/physical_nonworsening，test/rank_bound_valid，test/structured |
| svd_raw_128 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_raw_16 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_sparse_residual_16_8 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| svd_sparse_residual_32_32 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| uniform_centered_svd_128 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| uniform_centered_svd_8 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |

### day

测试原生 inflow MAE 为 3.097823。主候选 12 项，精度支持 6 项，严格支持 0 项。

NO_ELIGIBLE_CANDIDATE　nmf_stochastic

| candidate_id | mae | date_equal_relative_delta | worst_date_fraction | high_fraction | snapshot_zero_fraction_delta | legacy_inflow_zero_delta | solver_eligible | attention_probability_valid | physical_nonworsening | strict_low_rank_supported | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| key_group_average_64 | 3.72188 | 0.195639 | 0.323717 | 0.240154 | 0.0568129 | 0.0593216 | True | True | False | False | NOT_SUPPORTED |
| sample_pattern_pca_16 | 3.83474 | 0.231377 | 0.399677 | 0.29139 | 0.0786078 | 0.0791087 | True | False | False | False | NOT_SUPPORTED |
| shared_uv_64 | 3.44924 | 0.109057 | 0.213691 | 0.137314 | 0.0241621 | 0.0241223 | True | False | False | False | NOT_SUPPORTED |
| svd_clip_row_8 | 3.09498 | -0.00100046 | 0.00080246 | -0.000654726 | -0.00396424 | -0.00362291 | True | True | False | False | ACCURACY_ONLY_PASS |
| svd_raw_128 | 3.09781 | -4.35654e-06 | 3.52695e-06 | -8.15182e-06 | -1.18752e-06 | -5.17119e-07 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_raw_4 | 3.11805 | 0.00637883 | 0.0108359 | 0.00840578 | 0.00412344 | 0.00305313 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_16_8 | 3.0986 | 0.00023359 | 0.000884913 | 6.11866e-05 | 0.00106898 | 0.000987615 | True | False | False | False | ACCURACY_ONLY_PASS |
| svd_sparse_residual_32_32 | 3.09773 | -3.42576e-05 | 8.06851e-05 | -5.76107e-05 | 0.000176456 | 0.000135309 | True | False | False | False | ACCURACY_ONLY_PASS |
| topk_renorm_256 | 3.20061 | 0.0334289 | 0.0436821 | 0.0256824 | 0.0740833 | 0.0687383 | True | True | False | False | NOT_SUPPORTED |
| topk_uniform_tail_256 | 3.19566 | 0.0319422 | 0.0480227 | 0.0341112 | 0.0465635 | 0.0421835 | True | True | False | False | NOT_SUPPORTED |
| two_sided_group_average_64 | 3.7878 | 0.216669 | 0.346335 | 0.264483 | 0.0665575 | 0.0673378 | True | True | False | False | NOT_SUPPORTED |
| uniform_centered_svd_8 | 3.10251 | 0.00142426 | 0.00295002 | 0.00116782 | -0.000500399 | -9.31114e-05 | True | False | False | False | ACCURACY_ONLY_PASS |

精度通过但严格条件缺失。以下原因包括验证侧和测试侧。

| candidate_id | reasons |
|---|---|
| svd_clip_row_8 | validation/physical_nonworsening，validation/rank_bound_valid，validation/structured，test/physical_nonworsening，test/rank_bound_valid，test/structured |
| svd_raw_128 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_raw_4 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |
| svd_sparse_residual_16_8 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| svd_sparse_residual_32_32 | validation/attention_probability_valid，validation/physical_nonworsening，validation/rank_bound_valid，test/attention_probability_valid，test/physical_nonworsening，test/rank_bound_valid |
| uniform_centered_svd_8 | validation/attention_probability_valid，validation/physical_nonworsening，test/attention_probability_valid，test/physical_nonworsening |

物理变化按频率、候选、日期、状态和投影前后列在 physical_by_date.csv。下表列出精度通过项中各侧最大的逐窗恶化，计数单位为道路，幅度为全路均值。投影仅约束守恒，原生也可能违反非负或观测下界。

| frequency | split | side | date | candidate_id | field | change |
|---|---|---|---|---|---|---|
| 1h | test | final | 2023_04_29 | uniform_centered_svd_8 | max_change_negative_count_accumulation_start | 57 |
| 1h | test | final | 2023_04_30 | svd_sparse_residual_8_32 | max_change_negative_amount_outflow | 0.000908795 |
| 1h | test | final | 2023_04_29 | uniform_centered_svd_8 | max_change_below_count_accumulation_start | 57 |
| 1h | test | final | 2023_04_30 | svd_sparse_residual_8_32 | max_change_below_amount_outflow | 0.000908795 |
| 1h | test | final | 2023_04_28 | svd_sparse_residual_16_8 | max_change_conservation | 1.33453e-07 |
| 1h | test | raw | 2023_04_28 | svd_raw_8 | max_change_negative_count_accumulation_end | 55 |
| 1h | test | raw | 2023_04_30 | svd_sparse_residual_8_32 | max_change_negative_amount_inflow | 0.000940189 |
| 1h | test | raw | 2023_04_28 | svd_raw_8 | max_change_below_count_accumulation_end | 55 |
| 1h | test | raw | 2023_04_30 | svd_sparse_residual_8_32 | max_change_below_amount_inflow | 0.000940189 |
| 1h | test | raw | 2023_04_28 | svd_raw_8 | max_change_conservation | 0.00792077 |
| 1h | validation | final | 2023_04_22 | uniform_centered_svd_8 | max_change_negative_count_accumulation_start | 59 |
| 1h | validation | final | 2023_04_23 | uniform_centered_svd_8 | max_change_negative_amount_inflow | 0.000638053 |
| 1h | validation | final | 2023_04_22 | uniform_centered_svd_8 | max_change_below_count_accumulation_start | 59 |
| 1h | validation | final | 2023_04_23 | uniform_centered_svd_8 | max_change_below_amount_inflow | 0.000638053 |
| 1h | validation | final | 2023_04_25 | svd_clip_row_8 | max_change_conservation | 1.31164e-07 |
| 1h | validation | raw | 2023_04_22 | uniform_centered_svd_8 | max_change_negative_count_accumulation_start | 57 |
| 1h | validation | raw | 2023_04_23 | uniform_centered_svd_8 | max_change_negative_amount_inflow | 0.000677505 |
| 1h | validation | raw | 2023_04_22 | uniform_centered_svd_8 | max_change_below_count_accumulation_start | 57 |
| 1h | validation | raw | 2023_04_23 | uniform_centered_svd_8 | max_change_below_amount_inflow | 0.000677505 |
| 1h | validation | raw | 2023_04_24 | svd_raw_8 | max_change_conservation | 0.0110216 |
| 2h | test | final | 2023_04_29 | uniform_centered_svd_8 | max_change_negative_count_outflow | 147 |
| 2h | test | final | 2023_04_27 | svd_clip_row_8 | max_change_negative_amount_outflow | 0.000686426 |
| 2h | test | final | 2023_04_29 | uniform_centered_svd_8 | max_change_below_count_outflow | 147 |
| 2h | test | final | 2023_04_27 | svd_clip_row_8 | max_change_below_amount_outflow | 0.000686426 |
| 2h | test | final | 2023_04_28 | uniform_centered_svd_8 | max_change_conservation | 1.32775e-07 |
| 2h | test | raw | 2023_04_29 | uniform_centered_svd_8 | max_change_negative_count_inflow | 133 |
| 2h | test | raw | 2023_04_26 | svd_clip_row_8 | max_change_negative_amount_inflow | 0.000832419 |
| 2h | test | raw | 2023_04_29 | uniform_centered_svd_8 | max_change_below_count_inflow | 133 |
| 2h | test | raw | 2023_04_26 | svd_clip_row_8 | max_change_below_amount_inflow | 0.000832419 |
| 2h | test | raw | 2023_04_27 | uniform_centered_svd_8 | max_change_conservation | 0.0021524 |
| 2h | validation | final | 2023_04_22 | uniform_centered_svd_8 | max_change_negative_count_outflow | 203 |
| 2h | validation | final | 2023_04_25 | svd_clip_row_8 | max_change_negative_amount_outflow | 0.000686807 |
| 2h | validation | final | 2023_04_22 | uniform_centered_svd_8 | max_change_below_count_outflow | 203 |
| 2h | validation | final | 2023_04_25 | svd_clip_row_8 | max_change_below_amount_outflow | 0.000688332 |
| 2h | validation | final | 2023_04_23 | svd_raw_16 | max_change_conservation | 1.12935e-07 |
| 2h | validation | raw | 2023_04_22 | uniform_centered_svd_8 | max_change_negative_count_inflow | 197 |
| 2h | validation | raw | 2023_04_25 | svd_clip_row_8 | max_change_negative_amount_inflow | 0.000793242 |
| 2h | validation | raw | 2023_04_22 | uniform_centered_svd_8 | max_change_below_count_inflow | 197 |
| 2h | validation | raw | 2023_04_25 | svd_clip_row_8 | max_change_below_amount_inflow | 0.000793242 |
| 2h | validation | raw | 2023_04_24 | uniform_centered_svd_8 | max_change_conservation | 0.00713538 |
| 30min | test | final | 2023_04_27 | svd_clip_row_4 | max_change_negative_count_outflow | 135 |
| 30min | test | final | 2023_04_27 | svd_clip_row_4 | max_change_negative_amount_outflow | 0.000375131 |
| 30min | test | final | 2023_04_27 | svd_clip_row_4 | max_change_below_count_outflow | 135 |
| 30min | test | final | 2023_04_27 | svd_clip_row_4 | max_change_below_amount_outflow | 0.000375131 |
| 30min | test | final | 2023_04_27 | svd_sparse_residual_8_8 | max_change_conservation | 1.38413e-07 |
| 30min | test | raw | 2023_04_27 | svd_clip_row_4 | max_change_negative_count_outflow | 174 |
| 30min | test | raw | 2023_04_27 | svd_clip_row_4 | max_change_negative_amount_outflow | 0.000687384 |
| 30min | test | raw | 2023_04_27 | svd_clip_row_4 | max_change_below_count_outflow | 174 |
| 30min | test | raw | 2023_04_27 | svd_clip_row_4 | max_change_below_amount_outflow | 0.000687384 |
| 30min | test | raw | 2023_04_28 | svd_clip_row_4 | max_change_conservation | 0.00798996 |
| 30min | validation | final | 2023_04_22 | svd_sparse_residual_8_8 | max_change_negative_count_accumulation_end | 90 |
| 30min | validation | final | 2023_04_24 | svd_clip_row_4 | max_change_negative_amount_accumulation_end | 0.000526713 |
| 30min | validation | final | 2023_04_22 | svd_sparse_residual_8_8 | max_change_below_count_accumulation_end | 90 |
| 30min | validation | final | 2023_04_24 | svd_clip_row_4 | max_change_below_amount_accumulation_end | 0.00059404 |
| 30min | validation | final | 2023_04_23 | svd_raw_8 | max_change_conservation | 1.64951e-07 |
| 30min | validation | raw | 2023_04_25 | svd_clip_row_4 | max_change_negative_count_outflow | 226 |
| 30min | validation | raw | 2023_04_25 | svd_clip_row_4 | max_change_negative_amount_outflow | 0.00101058 |
| 30min | validation | raw | 2023_04_25 | svd_clip_row_4 | max_change_below_count_outflow | 226 |
| 30min | validation | raw | 2023_04_25 | svd_clip_row_4 | max_change_below_amount_outflow | 0.00101058 |
| 30min | validation | raw | 2023_04_23 | svd_raw_8 | max_change_conservation | 0.00438243 |
| day | test | final | 2023_04_26 | svd_raw_4 | max_change_negative_count_outflow | 425 |
| day | test | final | 2023_04_26 | svd_raw_4 | max_change_negative_amount_outflow | 0.0315332 |
| day | test | final | 2023_04_26 | svd_raw_4 | max_change_below_count_outflow | 425 |
| day | test | final | 2023_04_26 | svd_raw_4 | max_change_below_amount_outflow | 0.0314726 |
| day | test | final | 2023_04_28 | svd_sparse_residual_16_8 | max_change_conservation | 1.19082e-07 |
| day | test | raw | 2023_04_26 | svd_raw_4 | max_change_negative_count_inflow | 424 |
| day | test | raw | 2023_04_26 | svd_raw_4 | max_change_negative_amount_outflow | 0.0324111 |
| day | test | raw | 2023_04_26 | svd_raw_4 | max_change_below_count_inflow | 424 |
| day | test | raw | 2023_04_26 | svd_raw_4 | max_change_below_amount_outflow | 0.0322925 |
| day | test | raw | 2023_04_28 | svd_raw_4 | max_change_conservation | 0.0155394 |
| day | validation | final | 2023_04_23 | svd_raw_4 | max_change_negative_count_inflow | 405 |
| day | validation | final | 2023_04_23 | svd_raw_4 | max_change_negative_amount_outflow | 0.0066162 |
| day | validation | final | 2023_04_23 | svd_raw_4 | max_change_below_count_inflow | 405 |
| day | validation | final | 2023_04_23 | svd_raw_4 | max_change_below_amount_outflow | 0.0066162 |
| day | validation | final | 2023_04_24 | svd_sparse_residual_16_8 | max_change_conservation | 1.12214e-07 |
| day | validation | raw | 2023_04_23 | svd_raw_4 | max_change_negative_count_inflow | 391 |
| day | validation | raw | 2023_04_23 | svd_raw_4 | max_change_negative_amount_outflow | 0.00890906 |
| day | validation | raw | 2023_04_23 | svd_raw_4 | max_change_below_count_inflow | 391 |
| day | validation | raw | 2023_04_23 | svd_raw_4 | max_change_below_amount_outflow | 0.00890906 |
| day | validation | raw | 2023_04_22 | svd_raw_4 | max_change_conservation | 0.00500563 |

## RQ1 单矩阵谱和背景

spectrum_summary.csv 中训练和验证首个完整日各取 seed 42 三时段、四头。每个频率每个视图 24 个完整谱。下表给出达到 95% 平方能量的维数及前 16 维能量。其余窗口的截断结果以原始 Frobenius 能量作分母。随机谱未达到阈值时不推断真实秩下界。

| frequency | view | min95 | median95 | max95 | energy16 | effective |
|---|---|---|---|---|---|---|
| 1h | A | 1 | 3 | 9 | 0.994598 | 18.4901 |
| 1h | minus_J | 2 | 3 | 12 | 0.993146 | 20.3675 |
| 1h | minus_column | 3 | 5 | 13 | 0.991141 | 24.5177 |
| 1h | minus_train | 2 | 6.5 | 25 | 0.975874 | 49.9827 |
| 2h | A | 2 | 4 | 12 | 0.992566 | 21.9834 |
| 2h | minus_J | 2 | 3.5 | 13 | 0.991123 | 23.875 |
| 2h | minus_column | 3 | 5 | 16 | 0.988117 | 28.9691 |
| 2h | minus_train | 2 | 8 | 24 | 0.973363 | 57.5208 |
| 30min | A | 2 | 4 | 7 | 0.996761 | 15.9154 |
| 30min | minus_J | 2 | 4 | 8 | 0.996031 | 17.9709 |
| 30min | minus_column | 3 | 5 | 8 | 0.993653 | 22.7651 |
| 30min | minus_train | 3 | 9 | 15 | 0.97863 | 51.8754 |
| day | A | 1 | 4 | 8 | 0.99473 | 20.0618 |
| day | minus_J | 2 | 3.5 | 9 | 0.993477 | 21.9969 |
| day | minus_column | 3 | 5 | 9 | 0.9915 | 26.0243 |
| day | minus_train | 2 | 7.5 | 21 | 0.974986 | 54.8857 |

原始谱和去当前列均值谱之差衡量公共 key 偏好的贡献。减训练均值后剩下的是围绕冻结均值的样本变化。这些分解都不能给出交通因果关系。

## RQ2 从 A、AV 到任务

AV 仅有 24 列，不能反推 A 的秩。以下显示预指定 16 阶比较，分末步和全历史。固定参照只有独立进入主筛选时才可能获正式支持。

| frequency | scope | candidate_id | e_A | e_AV | out_proj | date_equal_relative_delta |
|---|---|---|---|---|---|---|
| 1h | all_history_all_heads | shared_uv_16 | 0.503689 | 0.249942 | 0.248906 | 0.545064 |
| 1h | all_history_all_heads | shared_uv_16~constant | 0.612761 | 0.32178 | 0.32663 | 0.908741 |
| 1h | all_history_all_heads | svd_raw_16 | 0.0526675 | 0.0202879 | 0.0144703 | -0.000104022 |
| 1h | all_history_all_heads | uniform_centered_svd_16 | 0.0550668 | 0.0131987 | 0.00654331 | 2.78119e-06 |
| 1h | last_history_all_heads | shared_uv_16 | 0.486521 | 0.236458 | 0.0678351 | 0.0123236 |
| 1h | last_history_all_heads | shared_uv_16~constant | 0.601927 | 0.316404 | 0.0879027 | 0.0211919 |
| 1h | last_history_all_heads | svd_raw_16 | 0.0564886 | 0.0211699 | 0.00425669 | 4.01455e-05 |
| 1h | last_history_all_heads | uniform_centered_svd_16 | 0.0588887 | 0.0139193 | 0.00191864 | 5.97281e-05 |
| 2h | all_history_all_heads | shared_uv_16 | 0.588017 | 0.281186 | 0.269025 | 0.419313 |
| 2h | all_history_all_heads | shared_uv_16~constant | 0.680114 | 0.362482 | 0.367462 | 0.851944 |
| 2h | all_history_all_heads | svd_raw_16 | 0.0637204 | 0.0252884 | 0.0164175 | -9.2601e-05 |
| 2h | all_history_all_heads | uniform_centered_svd_16 | 0.0664245 | 0.0160886 | 0.00725564 | -3.15006e-06 |
| 2h | last_history_all_heads | shared_uv_16 | 0.549774 | 0.257813 | 0.0709152 | 0.00839925 |
| 2h | last_history_all_heads | shared_uv_16~constant | 0.66116 | 0.354091 | 0.0946264 | 0.0136778 |
| 2h | last_history_all_heads | svd_raw_16 | 0.0644338 | 0.0244024 | 0.00475369 | -4.10215e-05 |
| 2h | last_history_all_heads | uniform_centered_svd_16 | 0.0670498 | 0.0163425 | 0.00225664 | -2.18097e-05 |
| 30min | all_history_all_heads | shared_uv_16 | 0.542531 | 0.226704 | 0.227687 | 0.438787 |
| 30min | all_history_all_heads | shared_uv_16~constant | 0.619604 | 0.283352 | 0.282406 | 0.717744 |
| 30min | all_history_all_heads | svd_raw_16 | 0.0483537 | 0.0164415 | 0.0126698 | 0.000186156 |
| 30min | all_history_all_heads | uniform_centered_svd_16 | 0.0508122 | 0.00927206 | 0.00393635 | 9.26407e-05 |
| 30min | last_history_all_heads | shared_uv_16 | 0.509273 | 0.207775 | 0.0586793 | 0.00810286 |
| 30min | last_history_all_heads | shared_uv_16~constant | 0.605725 | 0.273898 | 0.0728737 | 0.0110059 |
| 30min | last_history_all_heads | svd_raw_16 | 0.0511532 | 0.0163155 | 0.00361077 | 2.37308e-05 |
| 30min | last_history_all_heads | uniform_centered_svd_16 | 0.0537096 | 0.00965564 | 0.00126792 | 1.9754e-05 |
| day | all_history_all_heads | shared_uv_16 | 0.540687 | 0.260847 | 0.250181 | 0.277409 |
| day | all_history_all_heads | shared_uv_16~constant | 0.648697 | 0.367578 | 0.374647 | 0.828133 |
| day | all_history_all_heads | svd_raw_16 | 0.0630313 | 0.0247224 | 0.0170231 | 0.000240441 |
| day | all_history_all_heads | uniform_centered_svd_16 | 0.0655427 | 0.0162031 | 0.0080081 | 7.27188e-05 |
| day | last_history_all_heads | shared_uv_16 | 0.503172 | 0.223433 | 0.0631103 | -0.000631957 |
| day | last_history_all_heads | shared_uv_16~constant | 0.614813 | 0.336493 | 0.0955922 | 0.0015458 |
| day | last_history_all_heads | svd_raw_16 | 0.0598322 | 0.0215392 | 0.00454443 | 4.18183e-05 |
| day | last_history_all_heads | uniform_centered_svd_16 | 0.0622899 | 0.0137228 | 0.00195754 | -1.15836e-05 |

## RQ3 概率与求解

NMF 按唯一窗口、时间、头、预算及初值计。达到 CD 停止标准不保证全局最优。任何所需位置未收敛或发生零行回退，该比较仅供诊断。clip 失去原始秩保证。

| origin | split | cells | converged | fallback_rows | nonconverged |
|---|---|---|---|---|---|
| reused_from_r1 | train | 720 | 126 | 0 | 594 |
| reused_from_r1 | validation | 960 | 245 | 0 | 715 |

## RQ4 稀疏残差与分组

PCP 共 96 次，其中 96 次达到原始约束残差阈值。L 秩中位数 402.0，S 密度中位数 30.050%，组合存储相对稠密 FP32 中位数 1.476。迭代对偶残差只作诊断。旧证据缺少最优性证书，不能据此排除其他设置。

| optimality_status | solves |
|---|---|
| PRIMAL_ONLY / OPTIMALITY_NOT_VERIFIED | 96 |

matched_pairs.csv 列出分组与等组大小随机对照、稀疏和混合对照。未开展 NID 或历史流量分类对比。

## RQ5 共享方向

shared_subspace_gaps.csv 在同窗比较独立方向、共享方向、训练常数及随机基底。CE 与 UV 的总秩预算包含均匀背景。方向距离见 principal_distances.csv。

## RQ6 系数错配

下表为测试 seed 42 的日期均值。own_native 为自身相对原生的 MAE 差，swap_own 为替换相对自身的额外差。仅交换同头同位置的系数，保留接收方 V、标签、残差和训练基底。PCA 零系数与训练均值共用。

| frequency | candidate_id | variant | own_native | swap_own | swap_av |
|---|---|---|---|---|---|
| 1h | sample_pattern_pca_16 | constant | 1.30104 | 1.25741 | 0.083044 |
| 1h | sample_pattern_pca_16 | same_day_cross_period | 1.30104 | 2.1148 | 0.134783 |
| 1h | sample_pattern_pca_16 | same_period_cross_day | 1.30104 | 0.378142 | 0.0380294 |
| 1h | shared_uv_16 | constant | 1.66756 | 1.26551 | 0.0745411 |
| 1h | shared_uv_16 | same_day_cross_period | 1.66756 | 2.13172 | 0.123645 |
| 1h | shared_uv_16 | same_period_cross_day | 1.66756 | 0.403127 | 0.0388344 |
| 1h | shared_uv_32 | constant | 1.32929 | 1.53793 | 0.0930047 |
| 1h | shared_uv_32 | same_day_cross_period | 1.32929 | 2.49563 | 0.150668 |
| 1h | shared_uv_32 | same_period_cross_day | 1.32929 | 0.620274 | 0.0535431 |
| 1h | shared_uv_64 | constant | 0.932742 | 1.82207 | 0.115159 |
| 1h | shared_uv_64 | same_day_cross_period | 0.932742 | 2.86946 | 0.179344 |
| 1h | shared_uv_64 | same_period_cross_day | 0.932742 | 0.873905 | 0.072859 |
| 1h | shared_uv_8 | constant | 2.02395 | 0.920002 | 0.0511465 |
| 1h | shared_uv_8 | same_day_cross_period | 2.02395 | 1.82313 | 0.0941626 |
| 1h | shared_uv_8 | same_period_cross_day | 2.02395 | 0.275075 | 0.0265889 |
| 2h | sample_pattern_pca_16 | constant | 1.12292 | 1.29177 | 0.087418 |
| 2h | sample_pattern_pca_16 | same_day_cross_period | 1.12292 | 2.03591 | 0.140214 |
| 2h | sample_pattern_pca_16 | same_period_cross_day | 1.12292 | 0.320947 | 0.0300896 |
| 2h | shared_uv_16 | constant | 1.35943 | 1.40202 | 0.0815619 |
| 2h | shared_uv_16 | same_day_cross_period | 1.35943 | 2.08887 | 0.134858 |
| 2h | shared_uv_16 | same_period_cross_day | 1.35943 | 0.353607 | 0.0320649 |
| 2h | shared_uv_32 | constant | 1.00705 | 1.65713 | 0.110075 |
| 2h | shared_uv_32 | same_day_cross_period | 1.00705 | 2.38956 | 0.167554 |
| 2h | shared_uv_32 | same_period_cross_day | 1.00705 | 0.533218 | 0.05183 |
| 2h | shared_uv_64 | constant | 0.595474 | 2.0226 | 0.144005 |
| 2h | shared_uv_64 | same_day_cross_period | 0.595474 | 2.69017 | 0.204395 |
| 2h | shared_uv_64 | same_period_cross_day | 0.595474 | 0.804489 | 0.0806017 |
| 2h | shared_uv_8 | constant | 1.82734 | 0.94661 | 0.0500661 |
| 2h | shared_uv_8 | same_day_cross_period | 1.82734 | 1.82381 | 0.10115 |
| 2h | shared_uv_8 | same_period_cross_day | 1.82734 | 0.203726 | 0.0196502 |
| 30min | sample_pattern_pca_16 | constant | 1.25241 | 0.842088 | 0.059739 |
| 30min | sample_pattern_pca_16 | same_day_cross_period | 1.25241 | 1.54516 | 0.109534 |
| 30min | sample_pattern_pca_16 | same_period_cross_day | 1.25241 | 0.208472 | 0.0215952 |
| 30min | shared_uv_16 | constant | 1.48498 | 0.908464 | 0.0586684 |
| 30min | shared_uv_16 | same_day_cross_period | 1.48498 | 1.68388 | 0.109217 |
| 30min | shared_uv_16 | same_period_cross_day | 1.48498 | 0.184447 | 0.0230603 |
| 30min | shared_uv_32 | constant | 1.19612 | 1.13605 | 0.0753698 |
| 30min | shared_uv_32 | same_day_cross_period | 1.19612 | 1.91967 | 0.129789 |
| 30min | shared_uv_32 | same_period_cross_day | 1.19612 | 0.371703 | 0.0346325 |
| 30min | shared_uv_64 | constant | 0.721554 | 1.57402 | 0.100827 |
| 30min | shared_uv_64 | same_day_cross_period | 0.721554 | 2.32861 | 0.157332 |
| 30min | shared_uv_64 | same_period_cross_day | 0.721554 | 0.631044 | 0.0522467 |
| 30min | shared_uv_8 | constant | 1.78762 | 0.681715 | 0.0400374 |
| 30min | shared_uv_8 | same_day_cross_period | 1.78762 | 1.48722 | 0.0851532 |
| 30min | shared_uv_8 | same_period_cross_day | 1.78762 | 0.0408629 | 0.0128794 |
| day | sample_pattern_pca_16 | constant | 0.841551 | 1.54562 | 0.108024 |
| day | sample_pattern_pca_16 | same_day_cross_period | 0.841551 | 2.20625 | 0.152046 |
| day | sample_pattern_pca_16 | same_period_cross_day | 0.841551 | 0.455929 | 0.0564681 |
| day | shared_uv_16 | constant | 1.00613 | 1.6658 | 0.103698 |
| day | shared_uv_16 | same_day_cross_period | 1.00613 | 2.33812 | 0.145571 |
| day | shared_uv_16 | same_period_cross_day | 1.00613 | 0.523136 | 0.060789 |
| day | shared_uv_32 | constant | 0.760017 | 1.8191 | 0.123519 |
| day | shared_uv_32 | same_day_cross_period | 0.760017 | 2.51398 | 0.170752 |
| day | shared_uv_32 | same_period_cross_day | 0.760017 | 0.709094 | 0.0785803 |
| day | shared_uv_64 | constant | 0.489038 | 2.061 | 0.152566 |
| day | shared_uv_64 | same_day_cross_period | 0.489038 | 2.754 | 0.204136 |
| day | shared_uv_64 | same_period_cross_day | 0.489038 | 0.919957 | 0.105967 |
| day | shared_uv_8 | constant | 1.34417 | 1.34758 | 0.0741225 |
| day | shared_uv_8 | same_day_cross_period | 1.34417 | 2.05142 | 0.110533 |
| day | shared_uv_8 | same_period_cross_day | 1.34417 | 0.325975 | 0.0434566 |

## RQ7 头、历史与观测层

head_history_sensitivity.csv 包含各代表单头和单时刻干预。不得相加推断联合效果。intervention_by_stratum.csv 区分 raw、final、日期内窗口等权和道路分母汇总 pooled 值。snapshot_zero 使用最后一步 speed_observation_count，计数为记录数。obs_inflow_zero 只表示没有入流事件。

## RQ8 后验成本

cost_and_storage.csv 的时间单位为秒，预热一次后取五次中位数。full、spatial、suffix 为整窗。logits、softmax、construct、dense、factor 为末步单头，分别覆盖生成 A 的两个步骤、分解、稠密 AV 和因子 AV。total 含 A、分解、稠密 AV 与整窗后半段。进程峰值 RSS 包含模型、缓存与工作区。dynamic_bytes 与固定部署资产分列。PCA 模式数不限制矩阵秩，UV 还要部署左右基底。Top-K、低秩加稀疏与分组均依赖已有 A，不能据此推断整窗加速。

| frequency | full | spatial | suffix | dense | logits | softmax | process_peak_rss_kib |
|---|---|---|---|---|---|---|---|
| 1h | 0.113545 | 0.0440065 | 0.0179036 | 0.000670159 | 0.00141639 | 0.000853887 | 1087072 |
| 2h | 0.12332 | 0.0482398 | 0.0181982 | 0.000648558 | 0.00131763 | 0.000737835 | 1101992 |
| 30min | 0.139997 | 0.0488205 | 0.0282166 | 0.000495762 | 0.00133417 | 0.000744559 | 926972 |
| day | 0.119295 | 0.0456725 | 0.0167311 | 0.000617662 | 0.00117903 | 0.000764342 | 1102476 |
