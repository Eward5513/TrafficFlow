# E 组空间 QKVO 功能共享与降秩审计

状态：COMPLETE。审计编号：cpu2-e-qkvo-functional-sharing-20261212。
COMPLETE 只表示四个频率的强制样本、QC 和表都齐了。它不表示某个共享或低秩方案通过预注册门槛。

每个频率 246 个预注册策略。正式干预窗口是每频率验证 12 加测试 15，共 6642 条候选-窗口记录；四频率合计 26568。这是评价次数，不是同样次数的完整 native forward。

## 这次能分开的结论

验证集冻结了 135 条频率-策略-口径选择。同一策略的 strict_full 和 strict_accuracy 是两条记录。正式判定按每个频率发布的 catalog、验证冻结选择和测试 sidecar 枚举。冻结策略整侧缺行仍是 FROZEN_TEST_MISSING，并进入跨频率缺失汇总。窗口异常或 sidecar 缺失时 evidence_verified 为 false。原始窗口聚合只留在 diagnostic 列，不写成已核验的正式数字。测试确认只看该口径自己的 scoring status，并且窗口必须和 manifest 一致。重复窗、陌生窗或 period 不符时，即使原始数值过门槛，确认仍是 false。未冻结的测试分数记为探索。其中 accuracy 通过且物理门槛失败的有 30 条，两件事同时保留。日期等权相对变化和均值 MAE 比值分列，不互相替代。跨频率集合见 decision_support.csv，四频都冻结本身不是通过。冻结选择只说明这个 checkpoint 上的替换没有越过预注册描述门槛，不说明重新训练后会更好，也不说明 GPU 上已经更快。

## 1. Q/K 匹配空间和 V/O 传递空间

权重谱、动态表征和注意力行低秩回答的是不同问题。A 的低秩不能代替 WQ/WK 可低秩，也不能代替 WV/WO 或单头输出 Y 的有效维度。

| 频率 | 矩阵 | head | 数值秩 | 有效秩 | 95% rank |
|---|---|---:|---:|---:|---:|
| 30min | Q | 0 | 24 | 7.418829782347413 | 15 |
| 30min | K | 0 | 24 | 11.574509829522256 | 18 |
| 30min | V | 0 | 24 | 16.962406339575224 | 20 |
| 30min | O | 0 | 24 | 10.769068942504065 | 19 |
| 30min | M | 0 | 24 | 3.8848884008044036 | 10 |
| 1h | Q | 0 | 24 | 7.034915358034341 | 14 |
| 1h | K | 0 | 24 | 11.359502301309115 | 18 |
| 1h | V | 0 | 24 | 16.15879072924913 | 19 |
| 1h | O | 0 | 24 | 11.040106337490606 | 19 |
| 1h | M | 0 | 24 | 4.154807359449492 | 9 |
| 2h | Q | 0 | 24 | 7.166050122229512 | 15 |
| 2h | K | 0 | 24 | 11.439540465719292 | 18 |
| 2h | V | 0 | 24 | 16.747651383307208 | 20 |
| 2h | O | 0 | 24 | 9.982439107878752 | 19 |
| 2h | M | 0 | 24 | 3.701905335988825 | 9 |
| day | Q | 0 | 24 | 8.700666376399 | 16 |
| day | K | 0 | 24 | 11.616002390645695 | 17 |
| day | V | 0 | 24 | 16.717025254103483 | 20 |
| day | O | 0 | 24 | 11.162637539683987 | 19 |
| day | M | 0 | 24 | 4.063451186740078 | 10 |

## 2. A–G 冻结共享是否优于同规模随机类

分类只路由 query，不删除任何 key。mean_context 是先算出原生 AV 再按类平均，不能把 m/N 说成已经少算了注意力。mean_q 才是在算注意力之前合并 query。二者不相等。

| 频率 | 策略 | 验证流入相对变化 | 测试流入相对变化 | 选择 |
|---|---|---:|---:|---|
| 30min | B|mean_context|m1|rna|hall|dna|refB|laball | 0.8560 | NA | EXPLORATORY |
| 30min | B|mean_q|m1|rna|hall|dna|refB|laball | 1.0379 | NA | EXPLORATORY |
| 30min | C|mean_context|m4|rna|hall|dna|refC|laball | 0.0847 | NA | EXPLORATORY |
| 30min | C|mean_q|m4|rna|hall|dna|refC|laball | 0.0952 | NA | EXPLORATORY |
| 30min | G|mean_context|m4|rna|hall|d0|refC|laball | 0.8482 | NA | EXPLORATORY |
| 30min | G|mean_q|m4|rna|hall|d0|refC|laball | 1.0308 | NA | EXPLORATORY |
| 30min | G|mean_context|m4|rna|hall|d1|refC|laball | 0.8512 | NA | EXPLORATORY |
| 30min | G|mean_q|m4|rna|hall|d1|refC|laball | 1.0312 | NA | EXPLORATORY |
| 30min | C|mean_context|m8|rna|hall|dna|refC|laball | 0.0303 | NA | EXPLORATORY |
| 30min | C|mean_q|m8|rna|hall|dna|refC|laball | 0.0418 | NA | EXPLORATORY |
| 30min | G|mean_context|m8|rna|hall|d0|refC|laball | 0.8496 | NA | EXPLORATORY |
| 30min | G|mean_q|m8|rna|hall|d0|refC|laball | 1.0407 | NA | EXPLORATORY |
| 30min | G|mean_context|m8|rna|hall|d1|refC|laball | 0.8568 | NA | EXPLORATORY |
| 30min | G|mean_q|m8|rna|hall|d1|refC|laball | 1.0473 | NA | EXPLORATORY |
| 30min | C|mean_context|m16|rna|hall|dna|refC|laball | 0.0217 | NA | EXPLORATORY |
| 30min | C|mean_q|m16|rna|hall|dna|refC|laball | 0.0296 | NA | EXPLORATORY |
| 30min | G|mean_context|m16|rna|hall|d0|refC|laball | 0.8470 | NA | EXPLORATORY |
| 30min | G|mean_q|m16|rna|hall|d0|refC|laball | 1.0326 | NA | EXPLORATORY |
| 30min | G|mean_context|m16|rna|hall|d1|refC|laball | 0.8450 | NA | EXPLORATORY |
| 30min | G|mean_q|m16|rna|hall|d1|refC|laball | 1.0308 | NA | EXPLORATORY |
| 30min | D|mean_context|m4|rna|hall|dna|refD|laball | 0.0443 | NA | EXPLORATORY |
| 30min | D|mean_q|m4|rna|hall|dna|refD|laball | 0.0499 | NA | EXPLORATORY |
| 30min | G|mean_context|m4|rna|hall|d0|refD|laball | 0.8558 | NA | EXPLORATORY |
| 30min | G|mean_q|m4|rna|hall|d0|refD|laball | 1.0383 | NA | EXPLORATORY |
| 30min | G|mean_context|m4|rna|hall|d1|refD|laball | 0.8549 | NA | EXPLORATORY |
| 30min | G|mean_q|m4|rna|hall|d1|refD|laball | 1.0387 | NA | EXPLORATORY |
| 30min | D|mean_context|m8|rna|hall|dna|refD|laball | 0.0077 | NA | EXPLORATORY |
| 30min | D|mean_q|m8|rna|hall|dna|refD|laball | 0.0096 | NA | EXPLORATORY |
| 30min | G|mean_context|m8|rna|hall|d0|refD|laball | 0.8478 | NA | EXPLORATORY |
| 30min | G|mean_q|m8|rna|hall|d0|refD|laball | 1.0361 | NA | EXPLORATORY |
| 30min | G|mean_context|m8|rna|hall|d1|refD|laball | 0.8370 | NA | EXPLORATORY |
| 30min | G|mean_q|m8|rna|hall|d1|refD|laball | 1.0231 | NA | EXPLORATORY |
| 30min | D|mean_context|m16|rna|hall|dna|refD|laball | 0.0116 | NA | EXPLORATORY |
| 30min | D|mean_q|m16|rna|hall|dna|refD|laball | 0.0113 | NA | EXPLORATORY |
| 30min | G|mean_context|m16|rna|hall|d0|refD|laball | 0.8365 | NA | EXPLORATORY |
| 30min | G|mean_q|m16|rna|hall|d0|refD|laball | 1.0378 | NA | EXPLORATORY |
| 30min | G|mean_context|m16|rna|hall|d1|refD|laball | 0.8504 | NA | EXPLORATORY |
| 30min | G|mean_q|m16|rna|hall|d1|refD|laball | 1.0426 | NA | EXPLORATORY |
| 30min | E_ST|mean_context|m4|rna|hall|dna|refE_ST|laball | 0.0597 | NA | EXPLORATORY |
| 30min | E_ST|mean_q|m4|rna|hall|dna|refE_ST|laball | 0.0666 | NA | EXPLORATORY |

表中的验证/测试流入是日期等权相对变化。ratio_of_averaged_mae 是另一列，不与这个相对变化混用。同一 family 的两个 G draw 都保留。
level 为 FROZEN_TEST_PASS 只表示该 selection_mode 的测试通过。accuracy_pass_physical_fail 为真时，精度通过和物理门槛失败同时成立。

## 3. 合并 query 之后还能否保留预测

若 mean_context 接近 native 而 mean_q 明显变差，只能说当前模型的聚合结果可以共享，当前的 post-norm query 平均还不够。这不是已经实现的矩形加速。

窗口级 `sharing_method_gap.csv` 用同一 frequency、窗口、标签上下文和 m/draw 配对 mean_context 与 mean_q。日期汇总仍在 `intervention_by_date.csv`，两套口径不合并。train、validation、test 分开计数。
- train 方法差 0 行，两侧都在且标签一致 0 行，缺口或标签不一致 0 行，mean_q 减 mean_context 的范围是 无可用差值。
- validation 方法差 6432 行，两侧都在且标签一致 2784 行，缺口或标签不一致 3648 行，mean_q 减 mean_context 的范围是 -0.238814 到 1.05355。
- test 方法差 8040 行，两侧都在且标签一致 3480 行，缺口或标签不一致 4560 行，mean_q 减 mean_context 的范围是 -0.260161 到 1.00021。
- inflow_error 6696 行，两份 G 与真实值都在的 6696 行，支持数范围 3–3。方向：positive_means_real_worse_than_random。
- stratum_error 没有配对行。
- explained_energy 295488 行，两份 G 与真实值都在的 295488 行，支持数范围 3–3。方向：positive_means_real_explains_more_than_random。
解释率差值是真实类解释的能量减去随机类；误差差值是真实类误差减去随机类。正负号不能互换。A 只来自 seed-42 目标步，Q/K/V/AV/Y 来自全部描述窗口。
空标签哈希、重复父行、未定义数值或一侧空的道路分母都不计入支持数。真实与 G0 仍可比时保留这一对差值，G1 留 NA。native 和低秩策略不进入随机对照缺口。E_ST 不跨 context 比较。逐类范数只是诊断，因为 G 只保留类大小、没有逐类成员对应。

正式表行数：sharing_method_gap.csv 14472 行；matched_random_comparison.csv 302184 行；functional_subspace_retention.csv 267840 行；negative_magnitude.csv 212544 行；negative_by_date_stratum.csv 495936 行；gradient_pairs.csv 158208 行；gradient_class_stability.csv 400896 行；gradient_class_random_alignment.csv 124416 行；candidate_weight_residuals.csv 512 行；intervention_by_date.csv 8856 行；head_cross_similarity.csv 2160 行。窗级负值明细是各频率的 `negative_window_strata.csv.gz`，不另合并成一份裸 CSV。`class_functional_explained.csv`、`gradient_coverage.csv`、`intervention_strata.csv`、`matched_random_comparison.csv`、`negative_by_date_stratum.csv` 和 `negative_magnitude.csv` 按频率存放为 `tables/<frequency>__<name>.csv`；上面的行数是四个频率相加。没有行的表不能当成已经回答了对应问题。

## 4. head 是否有不同的共享需求

单头干预不能拼成一个没有实际跑过的混合结构。不同频率的同一 head 编号也不对齐语义。

单头记录 385 条。shared_remove 和 head_drop 只作诊断，不进入最小 rank/m 选择。

## 5. V/O 与 QKVO 降秩

VO_functional_aware 与 O 的 AV-aware 右奇异子空间是同一个候选，报告只记一次分数，并在 basis_meta 里给别名重合度。Q/K 降秩和 V/O 降秩可以分别成立，也可以在 QKVO 联合替换里放大损失。

降秩相关判定行 180。identity rank 24 是对照。Q/K 的 X-aware 还和上一轮同一策略的日期等权流入变化做了核对。

## 6. 按投影使用位置拆开的梯度

类别梯度是同一条 native VJP 按 token 位置相加。K/V 的位置是被读取的道路，不是发出 query 的道路损失。负余弦只说明当前共享参数上的使用位置统计不同，不证明拆成专家会提高精度。

梯度覆盖行数：589824。类贡献行数：248832。跨日配对行数：158208。同类稳定性行数：400896。

负值日期只在验证已冻结的策略内部比较，不把不同策略或不同 split 的最大值写成普遍结论。
正式最差日期只用 status 为 ready 的完整日期。重复窗口、陌生窗口、缺窗、incomplete、small、empty 都不能成为正式最差日期。
确认到的零道路窗计入窗口覆盖，不增加道路分母。
`window_p50_mean` 是窗口分位的平均，车辆单位沿用日期表里的负量。
诊断日期行 0，其中不进入正式最差日期。
- 1h test C|mean_context|m8|rna|hh3|dna|refC|laball flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test C|mean_context|m8|rna|hh3|dna|refC|laball observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test C|mean_context|m8|rna|hh3|dna|refC|laball target_inflow/positive 最差日期 2023_04_29：百分点 0.03437607425232046，候选负量 0.6724338531494141，原生负量 0.6701135635375977，道路分母 2909.0，窗口 3/3，状态 ready。
- 1h test D|mean_context|m8|rna|hh3|dna|refD|laball flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test D|mean_context|m8|rna|hh3|dna|refD|laball observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test D|mean_context|m8|rna|hh3|dna|refD|laball target_inflow/positive 最差日期 2023_04_26：百分点 0.0，候选负量 0.43592357635498047，原生负量 0.43400001525878906，道路分母 2887.0，窗口 3/3，状态 ready。
- 1h test E_ST|mean_context|m8|rna|hh3|dna|refE_ST|laball flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test E_ST|mean_context|m8|rna|hh3|dna|refE_ST|laball observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test E_ST|mean_context|m8|rna|hh3|dna|refE_ST|laball target_inflow/positive 最差日期 2023_04_26：百分点 0.0，候选负量 0.43834877014160156，原生负量 0.43400001525878906，道路分母 2887.0，窗口 3/3，状态 ready。
- 1h test F_AV|mean_context|m8|rna|hh1|dna|refF_AV|labh1 flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test F_AV|mean_context|m8|rna|hh1|dna|refF_AV|labh1 observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test F_AV|mean_context|m8|rna|hh1|dna|refF_AV|labh1 target_inflow/positive 最差日期 2023_04_28：百分点 0.03434065934065939，候选负量 0.20231056213378906，原生负量 0.1984109878540039，道路分母 2912.0，窗口 3/3，状态 ready。
- 1h test F_AV|mean_context|m8|rna|hh3|dna|refF_AV|labh3 flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test F_AV|mean_context|m8|rna|hh3|dna|refF_AV|labh3 observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test F_AV|mean_context|m8|rna|hh3|dna|refF_AV|labh3 target_inflow/positive 最差日期 2023_04_28：百分点 0.103021978021978，候选负量 0.2144460678100586，原生负量 0.1984109878540039，道路分母 2912.0，窗口 3/3，状态 ready。
- 1h test F_A|mean_context|m8|rna|hh0|dna|refF_A|labh0 flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test F_A|mean_context|m8|rna|hh0|dna|refF_A|labh0 observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test F_A|mean_context|m8|rna|hh0|dna|refF_A|labh0 target_inflow/positive 最差日期 2023_04_29：百分点 0.0，候选负量 0.5510902404785156，原生负量 0.6701135635375977，道路分母 2909.0，窗口 3/3，状态 ready。
- 1h test F_A|mean_context|m8|rna|hh3|dna|refF_A|labh3 flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test F_A|mean_context|m8|rna|hh3|dna|refF_A|labh3 observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test F_A|mean_context|m8|rna|hh3|dna|refF_A|labh3 target_inflow/positive 最差日期 2023_04_28：百分点 0.1373626373626374，候选负量 0.2288064956665039，原生负量 0.1984109878540039，道路分母 2912.0，窗口 3/3，状态 ready。
- 1h test F_O|mean_context|m8|rna|hh1|dna|refF_O|labh1 flow/high 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 1407.0，窗口 3/3，状态 ready。
- 1h test F_O|mean_context|m8|rna|hh1|dna|refF_O|labh1 observation/observed 最差日期 2023_04_26：百分点 0.0，候选负量 0.0，原生负量 0.0，道路分母 2280.0，窗口 3/3，状态 ready。
- 1h test F_O|mean_context|m8|rna|hh1|dna|refF_O|labh1 target_inflow/positive 最差日期 2023_04_28：百分点 0.103021978021978，候选负量 0.20821571350097656，原生负量 0.1984109878540039，道路分母 2912.0，窗口 3/3，状态 ready。
其余冻结策略的日期见 `negative_by_date_stratum.csv`。上面的选择来源是 validation 已冻结策略。

高流量路序：
- 30min：归档 identity 指向生成器 24b4439118bd08ab7bd38aa3d88e41b2fa910e66，30min seed-42 训练流入的两个切点和逐路标签都对上。路序 same_order。门槛超限是该路组上的正式结果。
- 1h：归档 identity 指向生成器 24b4439118bd08ab7bd38aa3d88e41b2fa910e66，30min seed-42 训练流入的两个切点和逐路标签都对上。路序 same_order。门槛超限是该路组上的正式结果。
- 2h：归档 identity 指向生成器 24b4439118bd08ab7bd38aa3d88e41b2fa910e66，30min seed-42 训练流入的两个切点和逐路标签都对上。路序 same_order。门槛超限是该路组上的正式结果。
- day：归档 identity 指向生成器 24b4439118bd08ab7bd38aa3d88e41b2fa910e66，30min seed-42 训练流入的两个切点和逐路标签都对上。路序 same_order。门槛超限是该路组上的正式结果。

固定基底迁移按 split 分开：test 148800 行，validation 119040 行。这些行比较的是训练期基底和该 split 的窗口，不把 train、validation、test 合成一个分数。

## 7. 计算量口径

本次没有训练，也没有 GPU kernel 计时。mean_context、shared_remove 和 head_drop 复用已经算完的 native context，不声称减少原始全局注意力。mean_q 和窄 V/O 的 MAC 只写在 future 列，future_is_executed_here 为 false。

## 图

- `weight_effective_rank.png`
- `sharing_test_inflow.png`
- `low_rank_curves.png`
- `functional_explained.png`

## 边界

- 每个频率只有训练 seed 42 的一个 checkpoint。干预和梯度的正式评分窗口是 seed 42 的 27 个窗口，不是全测试集。
- 1% 和 2% 是预注册描述门槛，不是显著性检验。accuracy_only 不替代原来的物理约束门槛。
- 负值幅度是诊断，没有另设通过阈值。
- E 的 NID 来自当前 checkpoint。E_ST 使用训练历史流入。它们都不是随机初始化之前就存在的类别。
- F_A / F_AV / F_O 依赖已经训练好的模型，是机制参照，不是可直接部署的物理先验。

[查找本批原件和旧提交](../../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
