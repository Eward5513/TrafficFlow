# Adaptive32 道路类别硬路由专家审计

队列任务 16 个，已完成 0 个。精度和机制分开记录。负的 delta 表示专家运行的误差低于 D 组。

## 精度

1. FFN 专家化是否有效：当前证据不足。
2. Head 专家化是否有效：当前证据不足。
3. 联合专家化是否优于单独专家化：当前证据不足。对照运行还没有齐。
4. Value MLP 专家化是否有额外收益：当前证据不足。
5. 哪些道路类别获得改善：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
6. 哪些道路类别出现退化：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
7. 最高流量 30% 道路是否改善：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
8. 历史异常交通状态是否改善：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
9. 直接观测信息利用是否改善：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
10. 渗透率波动适应是否改善：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
11. 专家是否学到不同计算函数：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
12. 类别间梯度冲突是否减轻：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
13. 是否造成新的梯度冲突或训练不平衡：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
14. 四个专家是否足够：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
15. 哪些专家有合并可能：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
16. 哪些类别需要进一步拆分：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
17. 整体退化时哪些局部机制仍然有效：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。
18. 下一步最值得验证的假设：见同目录的分组表。没有完成的运行保持“当前证据不足”，不把缺测写成方法失败。

## 机制

专家交换、参数平均和函数相似性使用一个验证窗口，并在 `expert_swap_matrix.csv` 中标明抽样范围。它不用于挑选 checkpoint。

## QC

- 16 unique jobs: PASS. 16
- train-only class file: PASS. 774f40ce5a4234462fa029eba156fdc34868dca3c191349ab7baff85133559d5
- same classes for every run: PASS. one shared npz
- 1406 roads, one class each: PASS. [421, 282, 281, 422]
- route restores road order: PASS. checked when the model is constructed
- expert storage independent: NOT_APPLICABLE. checked before training and recorded in expert_initialization.json
- experts enter AdamW: NOT_APPLICABLE. startup assertion
- experts receive gradients: NOT_APPLICABLE. see expert_gradient_statistics.csv when present
- parameter counts match the design: PASS. E1 851200, E2 712972, E3 865036, E4 866092
- d_model stays 96: PASS. configs
- FFN hidden stays 176: PASS. configs
- temporal and spatial attention stay shared: PASS. one T and one S module
- speed gate stays shared: PASS. value experts do not wrap the gate
- conservation projection stays shared: PASS. not an expert module
- existing monitor remains enabled: NOT_APPLICABLE. monitor_enabled true
- expert monitor has no standing probe failure: NOT_APPLICABLE. inspect expert_routing.jsonl anomalies after training
- completed runs have 100 epochs: NOT_APPLICABLE. confirm training_history length
- both checkpoints saved: NOT_APPLICABLE. format-2 completion requires both
- five test seeds share labels: NOT_APPLICABLE. loader raises if a seed label differs
- paired with D: NOT_APPLICABLE. same truth array
- class contributions reconstruct global MAE: NOT_APPLICABLE. identity rows
- normal route replays the saved prediction: NOT_APPLICABLE. first test item
- intervention restores parameter hash: NOT_APPLICABLE. mechanism status
- no extra training loss: PASS. loss remains final MAE plus 0.5 raw MAE
- other running experiments were not stopped: PASS. scheduler only launches on idle GPUs and withdraws on a race

