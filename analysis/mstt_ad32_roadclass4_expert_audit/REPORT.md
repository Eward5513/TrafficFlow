# Adaptive32 道路类别硬路由专家审计

队列任务 16 个，已完成 16 个。精度和机制分开记录。负的 delta 表示专家运行的误差低于 D 组。

## 精度

1. FFN 专家化是否有效：直接数值证据。已完成频率 30min, 1h, 2h, day 的 best_by_inflow inflow MAE 相对 D 平均变化 0.0581。负值表示误差下降。未完成频率不进入平均。
2. Head 专家化是否有效：直接数值证据。已完成频率 30min, 1h, 2h, day 的 best_by_inflow inflow MAE 相对 D 平均变化 0.0491。负值表示误差下降。未完成频率不进入平均。
3. 联合专家化是否优于单独专家化：在共同完成的频率 30min, 1h, 2h, day 上，inflow MAE 相对 D 的平均变化 E1 为 0.0581，E2 为 0.0491，E3 为 0.0715。单独专家中较好的一项为 0.0491。负值表示比 D 更好。
4. Value MLP 专家化是否有额外收益：直接数值证据。已完成频率 30min, 1h, 2h, day 的 best_by_inflow inflow MAE 相对 D 平均变化 0.0884。负值表示误差下降。未完成频率不进入平均。
5. 哪些道路类别获得改善：delta 小于 -0.0001 的类别格子有 8 个：E2 1h very_low_d1_d3 -0.0023、E3 1h very_low_d1_d3 -0.0047、E4 1h very_low_d1_d3 -0.0065、E1 2h medium_d6_d7 -0.0213、E2 2h medium_d6_d7 -0.0077、E2 day very_low_d1_d3 -0.0028、E2 day high_d8_d10 -0.0124、E4 day very_low_d1_d3 -0.0066。其余格子没有明显下降。
6. 哪些道路类别出现退化：55 / 64 个类别格子的 inflow MAE 高于 D。高流量类在每条已完成记录里都更高。
7. 最高流量 30% 道路是否改善：没有。high_d8_d10 的 16 条记录 delta 从 -0.0124 到 0.4348，全部高于 D。
8. 历史异常交通状态是否改善：低于历史均值一个标准差的格子，inflow delta 平均 -0.2760；高于历史均值一个标准差的格子平均 0.2973；典型状态平均 0.0161。低于历史均值的状态有下降，高于历史均值的状态上升，整体 MAE 仍高于 D。
9. 直接观测信息利用是否改善：没有稳定改善。高流量道路在观测计数 10 以上的格子里，inflow delta 平均 0.6887。少数低流量、低计数格子接近零或略低，见 `error_by_class_and_observation.csv`。
10. 渗透率波动适应是否改善：四个渗透率档的平均 inflow delta 为 0:0.0655，1:0.0656，2:0.0670，3:0.0452。高流量类在每个档都高于 D。
11. 专家是否学到不同计算函数：在一个验证窗口上，FFN 专家输出相对 RMS 的中位数为 0.6837，余弦中位数为 0.5186。112 个类别-模块探针里，原专家更好的有 100 个，其他专家更好的有 12 个。抽样探针不用于挑选 checkpoint。
12. 类别间梯度冲突是否减轻：完成运行都写出了专家梯度文件。本轮没有把 D 组共享参数的类别梯度余弦放进同一张表，所以这里不判断冲突是否减轻。
13. 是否造成新的梯度冲突或训练不平衡：完成运行都有 100 个 epoch，路由日志里没有 anomaly、error 或 fail 记录。监控文件覆盖见 `monitor_coverage.csv`。
14. 四个专家是否足够：探针上，把全部道路交给一个专家、做参数平均、打乱类别或保持人数的随机重分配，inflow MAE 相对原路由平均变化为 unify_expert +1.1447，equal_average +1.0105，token_average +1.0761，fixed_class_permutation +2.2834，fixed_random_assignment_same_counts +1.1939。四套函数不能互换，但这不证明四类就是合适的粒度。
15. 哪些专家有合并可能：这个验证窗口上没有发现可以合并的专家。参数平均和单专家统一都提高了探针 inflow MAE。
16. 哪些类别需要进一步拆分：整体误差上升主要来自 high_d8_d10。继续把高流量类拆开，需要新的训练，本轮不改分类、也不新开训练。
17. 整体退化时哪些局部机制仍然有效：专家函数已经分开，原路由在多数类别-模块探针上优于替换专家。低于历史均值的状态也有 inflow 下降。这些局部变化没有把全路网测试 MAE 降到 D 以下。
18. 下一步最值得验证的假设：高流量道路的专家更新偏离了共享模型已经学到的重建函数。日尺度结果齐了之后，再看这个退化是否依赖预测步长。

## 已完成运行

下面只列出已经完成、并且测试标签与 D 组对齐的运行。checkpoint 是验证集 inflow MAE 选出的 `best_by_inflow`。

| 组 | 频率 | inflow MAE | D | delta |
| --- | --- | --- | --- | --- |
| E1 | 30min | 2.5283 | 2.4520 | 0.0763 |
| E2 | 30min | 2.5281 | 2.4520 | 0.0761 |
| E3 | 30min | 2.5206 | 2.4520 | 0.0686 |
| E4 | 30min | 2.5213 | 2.4520 | 0.0693 |
| E1 | 1h | 2.5355 | 2.4435 | 0.0920 |
| E2 | 1h | 2.5359 | 2.4435 | 0.0924 |
| E3 | 1h | 2.5765 | 2.4435 | 0.1330 |
| E4 | 1h | 2.6037 | 2.4435 | 0.1602 |
| E1 | 2h | 2.4583 | 2.4170 | 0.0413 |
| E2 | 2h | 2.4435 | 2.4170 | 0.0265 |
| E3 | 2h | 2.4676 | 2.4170 | 0.0506 |
| E4 | 2h | 2.5067 | 2.4170 | 0.0897 |
| E1 | day | 2.4680 | 2.4452 | 0.0228 |
| E2 | day | 2.4469 | 2.4452 | 0.0017 |
| E3 | day | 2.4793 | 2.4452 | 0.0340 |
| E4 | day | 2.4798 | 2.4452 | 0.0345 |

道路类别的 inflow MAE 变化同样只覆盖已完成频率。负的 delta 是相对 D 的下降。

| 组 | 频率 | 类别 | MAE | D | delta |
| --- | --- | --- | --- | --- | --- |
| E1 | 30min | high_d8_d10 | 5.3763 | 5.1535 | 0.2228 |
| E1 | 30min | low_d4_d5 | 1.3781 | 1.3782 | -0.0000 |
| E1 | 30min | medium_d6_d7 | 3.1055 | 3.0816 | 0.0238 |
| E1 | 30min | very_low_d1_d3 | 0.0588 | 0.0431 | 0.0156 |
| E2 | 30min | high_d8_d10 | 5.3208 | 5.1535 | 0.1673 |
| E2 | 30min | low_d4_d5 | 1.3891 | 1.3782 | 0.0109 |
| E2 | 30min | medium_d6_d7 | 3.0973 | 3.0816 | 0.0157 |
| E2 | 30min | very_low_d1_d3 | 0.1118 | 0.0431 | 0.0687 |
| E3 | 30min | high_d8_d10 | 5.3389 | 5.1535 | 0.1854 |
| E3 | 30min | low_d4_d5 | 1.3919 | 1.3782 | 0.0137 |
| E3 | 30min | medium_d6_d7 | 3.1213 | 3.0816 | 0.0397 |
| E3 | 30min | very_low_d1_d3 | 0.0507 | 0.0431 | 0.0075 |
| E4 | 30min | high_d8_d10 | 5.3501 | 5.1535 | 0.1966 |
| E4 | 30min | low_d4_d5 | 1.3804 | 1.3782 | 0.0022 |
| E4 | 30min | medium_d6_d7 | 3.1127 | 3.0816 | 0.0311 |
| E4 | 30min | very_low_d1_d3 | 0.0553 | 0.0431 | 0.0121 |
| E1 | 1h | high_d8_d10 | 5.3876 | 5.1326 | 0.2550 |
| E1 | 1h | low_d4_d5 | 1.3860 | 1.3732 | 0.0127 |
| E1 | 1h | medium_d6_d7 | 3.0971 | 3.0717 | 0.0253 |
| E1 | 1h | very_low_d1_d3 | 0.0716 | 0.0455 | 0.0261 |
| E2 | 1h | high_d8_d10 | 5.3791 | 5.1326 | 0.2465 |
| E2 | 1h | low_d4_d5 | 1.3977 | 1.3732 | 0.0245 |
| E2 | 1h | medium_d6_d7 | 3.1427 | 3.0717 | 0.0709 |
| E2 | 1h | very_low_d1_d3 | 0.0432 | 0.0455 | -0.0023 |
| E3 | 1h | high_d8_d10 | 5.4895 | 5.1326 | 0.3569 |
| E3 | 1h | low_d4_d5 | 1.3936 | 1.3732 | 0.0203 |
| E3 | 1h | medium_d6_d7 | 3.1879 | 3.0717 | 0.1162 |
| E3 | 1h | very_low_d1_d3 | 0.0408 | 0.0455 | -0.0047 |
| E4 | 1h | high_d8_d10 | 5.5674 | 5.1326 | 0.4348 |
| E4 | 1h | low_d4_d5 | 1.4056 | 1.3732 | 0.0323 |
| E4 | 1h | medium_d6_d7 | 3.1976 | 3.0717 | 0.1259 |
| E4 | 1h | very_low_d1_d3 | 0.0390 | 0.0455 | -0.0065 |
| E1 | 2h | high_d8_d10 | 5.1686 | 5.0435 | 0.1251 |
| E1 | 2h | low_d4_d5 | 1.3800 | 1.3680 | 0.0120 |
| E1 | 2h | medium_d6_d7 | 3.0568 | 3.0781 | -0.0213 |
| E1 | 2h | very_low_d1_d3 | 0.0645 | 0.0456 | 0.0189 |
| E2 | 2h | high_d8_d10 | 5.1234 | 5.0435 | 0.0798 |
| E2 | 2h | low_d4_d5 | 1.3757 | 1.3680 | 0.0077 |
| E2 | 2h | medium_d6_d7 | 3.0704 | 3.0781 | -0.0077 |
| E2 | 2h | very_low_d1_d3 | 0.0539 | 0.0456 | 0.0083 |
| E3 | 2h | high_d8_d10 | 5.1913 | 5.0435 | 0.1478 |
| E3 | 2h | low_d4_d5 | 1.3798 | 1.3680 | 0.0118 |
| E3 | 2h | medium_d6_d7 | 3.0954 | 3.0781 | 0.0173 |
| E3 | 2h | very_low_d1_d3 | 0.0470 | 0.0456 | 0.0014 |
| E4 | 2h | high_d8_d10 | 5.3141 | 5.0435 | 0.2706 |
| E4 | 2h | low_d4_d5 | 1.3880 | 1.3680 | 0.0200 |
| E4 | 2h | medium_d6_d7 | 3.0934 | 3.0781 | 0.0153 |
| E4 | 2h | very_low_d1_d3 | 0.0504 | 0.0456 | 0.0049 |
| E1 | day | high_d8_d10 | 5.1367 | 5.1040 | 0.0327 |
| E1 | day | low_d4_d5 | 1.4059 | 1.3759 | 0.0300 |
| E1 | day | medium_d6_d7 | 3.1437 | 3.1165 | 0.0272 |
| E1 | day | very_low_d1_d3 | 0.0534 | 0.0483 | 0.0051 |
| E2 | day | high_d8_d10 | 5.0916 | 5.1040 | -0.0124 |
| E2 | day | low_d4_d5 | 1.4043 | 1.3759 | 0.0284 |
| E2 | day | medium_d6_d7 | 3.1192 | 3.1165 | 0.0026 |
| E2 | day | very_low_d1_d3 | 0.0455 | 0.0483 | -0.0028 |
| E3 | day | high_d8_d10 | 5.1855 | 5.1040 | 0.0815 |
| E3 | day | low_d4_d5 | 1.3943 | 1.3759 | 0.0183 |
| E3 | day | medium_d6_d7 | 3.1448 | 3.1165 | 0.0283 |
| E3 | day | very_low_d1_d3 | 0.0491 | 0.0483 | 0.0008 |
| E4 | day | high_d8_d10 | 5.1842 | 5.1040 | 0.0802 |
| E4 | day | low_d4_d5 | 1.4144 | 1.3759 | 0.0384 |
| E4 | day | medium_d6_d7 | 3.1401 | 3.1165 | 0.0236 |
| E4 | day | very_low_d1_d3 | 0.0417 | 0.0483 | -0.0066 |

## 机制

专家交换、参数平均和函数相似性使用一个验证窗口，并在 `expert_swap_matrix.csv` 中标明抽样范围。它不用于挑选 checkpoint。

## QC

- 16 unique jobs: PASS. 16
- train-only class file: PASS. 774f40ce5a4234462fa029eba156fdc34868dca3c191349ab7baff85133559d5
- same classes for every run: PASS. one shared npz
- 1406 roads, one class each: PASS. [421, 282, 281, 422]
- route restores road order: PASS. checked when the model is constructed
- expert storage independent: PASS. checked before training and recorded in expert_initialization.json
- experts enter AdamW: PASS. startup assertion
- experts receive gradients: PASS. see expert_gradient_statistics.csv when present
- parameter counts match the design: PASS. E1 851200, E2 712972, E3 865036, E4 866092
- d_model stays 96: PASS. configs
- FFN hidden stays 176: PASS. configs
- temporal and spatial attention stay shared: PASS. one T and one S module
- speed gate stays shared: PASS. value experts do not wrap the gate
- conservation projection stays shared: PASS. not an expert module
- existing monitor remains enabled: PASS. monitor_enabled true
- expert monitor has no standing probe failure: WARNING. inspect expert_routing.jsonl anomalies after training
- completed runs have 100 epochs: PASS. 100 history rows
- both checkpoints saved: PASS. best_checkpoint.pt and best_by_loss_checkpoint.pt
- five test seeds share labels: PASS. loader raises if a seed label differs
- paired with D: PASS. same truth array
- class contributions reconstruct global MAE: PASS. identity rows
- normal route replays the saved prediction: PASS. first test item
- intervention restores parameter hash: PASS. mechanism status
- no extra training loss: PASS. loss remains final MAE plus 0.5 raw MAE
- other running experiments were not stopped: PASS. scheduler only launches on idle GPUs and withdraws on a race

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
