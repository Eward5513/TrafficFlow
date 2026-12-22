# Temporal Mix E 表征学习

部分结果。缺失和失败见 coverage.json 与 QC.json。

主角色按验证流入 MAE 选优。各项误差差值为候选减参照，负值表示改善。表中为物理单位、投影后、五次观测抽样等权均值。抽样标准差采用 ddof=1。辅助角色、投影前、各 seed 和分层分母详见 tables。空值表示缺失、无支持或分母为零。

## 1h

|模型|切分|对照|inflow|outflow|accumulation_start|accumulation_end|
|---|---|---|---:|---:|---:|---:|
|width112|validation|e|NA|NA|NA|NA|
|width112|validation|stage2_96|NA|NA|NA|NA|
|width112|test|e|NA|NA|NA|NA|
|width112|test|stage2_96|NA|NA|NA|NA|
|frozen96|validation|e|NA|NA|NA|NA|
|frozen96|validation|stage2_96|NA|NA|NA|NA|
|frozen96|validation|width112|NA|NA|NA|NA|
|frozen96|validation|adaptive0|NA|NA|NA|NA|
|frozen96|test|e|NA|NA|NA|NA|
|frozen96|test|stage2_96|NA|NA|NA|NA|
|frozen96|test|width112|NA|NA|NA|NA|
|frozen96|test|adaptive0|NA|NA|NA|NA|

### stage2_96

主角色 epoch 82，总参数 / 可训练参数 164264 / 164264。本模型耗时 12336.1 秒，计入继承预训练后 12336.1 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.262597 / 2.14318 / NA，time 0.260038 / 9.07945 / NA，interaction 0.477365 / 11.3799 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.275006 / 1.96202 / NA，time 0.286765 / 8.37825 / NA，interaction 0.438228 / 12.6911 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.275977 / 1.9555 / NA，time 0.288088 / 8.25441 / NA，interaction 0.435935 / 12.6468 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### width112

主角色 epoch 41，总参数 / 可训练参数 223192 / 223192。本模型耗时 17888.6 秒，计入继承预训练后 17888.6 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.164315 / 1.76865 / NA，time 0.317243 / 6.09974 / NA，interaction 0.518442 / 10.9875 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.171439 / 1.67064 / NA，time 0.342817 / 5.56182 / NA，interaction 0.485743 / 11.1514 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.172296 / 1.6658 / NA，time 0.34487 / 5.46864 / NA，interaction 0.482834 / 11.0814 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### frozen96

主角色 epoch 80，总参数 / 可训练参数 164264 / 139080。本模型耗时 17305.4 秒，计入继承预训练后 32167.6 秒。跨机器耗时仅供参考。
冻结三表与同频 Adaptive0 源的逐字节及优化器核验通过 3/3。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.130184 / 2.43153 / NA，time 0.256423 / 12.1592 / NA，interaction 0.613393 / 15.0984 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.135454 / 2.30198 / NA，time 0.243845 / 13.3951 / NA，interaction 0.620701 / 16.0481 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.137299 / 2.30751 / NA，time 0.242412 / 13.2399 / NA，interaction 0.62029 / 15.9746 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。


## 2h

|模型|切分|对照|inflow|outflow|accumulation_start|accumulation_end|
|---|---|---|---:|---:|---:|---:|
|width112|validation|e|NA|NA|NA|NA|
|width112|validation|stage2_96|NA|NA|NA|NA|
|width112|test|e|NA|NA|NA|NA|
|width112|test|stage2_96|NA|NA|NA|NA|
|frozen96|validation|e|NA|NA|NA|NA|
|frozen96|validation|stage2_96|NA|NA|NA|NA|
|frozen96|validation|width112|NA|NA|NA|NA|
|frozen96|validation|adaptive0|NA|NA|NA|NA|
|frozen96|test|e|NA|NA|NA|NA|
|frozen96|test|stage2_96|NA|NA|NA|NA|
|frozen96|test|width112|NA|NA|NA|NA|
|frozen96|test|adaptive0|NA|NA|NA|NA|

### stage2_96

主角色 epoch 61，总参数 / 可训练参数 164264 / 164264。本模型耗时 12688.3 秒，计入继承预训练后 12688.3 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.217916 / 2.0116 / NA，time 0.341935 / 6.55782 / NA，interaction 0.440149 / 13.5981 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.248032 / 1.8952 / NA，time 0.2942 / 6.5237 / NA，interaction 0.457768 / 13.5558 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.249224 / 1.8911 / NA，time 0.294094 / 6.42347 / NA，interaction 0.456682 / 13.4832 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### width112

主角色 epoch 59，总参数 / 可训练参数 223192 / 223192。本模型耗时 17667.2 秒，计入继承预训练后 17667.2 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.142651 / 1.96346 / NA，time 0.421758 / 5.86167 / NA，interaction 0.435591 / 13.1559 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.161483 / 1.86409 / NA，time 0.377796 / 5.9934 / NA，interaction 0.460722 / 12.575 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.161728 / 1.85754 / NA，time 0.379687 / 5.92648 / NA，interaction 0.458586 / 12.4578 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### frozen96

主角色 epoch 60，总参数 / 可训练参数 164264 / 139080。本模型耗时 17165.3 秒，计入继承预训练后 42856.3 秒。跨机器耗时仅供参考。
冻结三表与同频 Adaptive0 源的逐字节及优化器核验通过 3/3。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.117603 / 2.23685 / NA，time 0.263633 / 14.2038 / NA，interaction 0.618764 / 15.0717 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.128107 / 1.99195 / NA，time 0.227092 / 14.6343 / NA，interaction 0.644801 / 15.044 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.129763 / 1.98844 / NA，time 0.226033 / 14.4809 / NA，interaction 0.644205 / 14.9864 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。


## 30min

|模型|切分|对照|inflow|outflow|accumulation_start|accumulation_end|
|---|---|---|---:|---:|---:|---:|
|width112|validation|e|NA|NA|NA|NA|
|width112|validation|stage2_96|NA|NA|NA|NA|
|width112|test|e|NA|NA|NA|NA|
|width112|test|stage2_96|NA|NA|NA|NA|
|frozen96|validation|e|NA|NA|NA|NA|
|frozen96|validation|stage2_96|NA|NA|NA|NA|
|frozen96|validation|width112|NA|NA|NA|NA|
|frozen96|validation|adaptive0|NA|NA|NA|NA|
|frozen96|test|e|NA|NA|NA|NA|
|frozen96|test|stage2_96|NA|NA|NA|NA|
|frozen96|test|width112|NA|NA|NA|NA|
|frozen96|test|adaptive0|NA|NA|NA|NA|

### stage2_96

主角色 epoch 95，总参数 / 可训练参数 165416 / 165416。本模型耗时 12390.6 秒，计入继承预训练后 12390.6 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.215776 / 2.25354 / NA，time 0.297806 / 6.26485 / NA，interaction 0.486418 / 14.907 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.240009 / 2.12484 / NA，time 0.278456 / 6.53788 / NA，interaction 0.481535 / 15.325 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.24067 / 2.11613 / NA，time 0.278361 / 6.42 / NA，interaction 0.480969 / 15.2579 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### width112

主角色 epoch 49，总参数 / 可训练参数 224344 / 224344。本模型耗时 17789.4 秒，计入继承预训练后 17789.4 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.186599 / 1.97339 / NA，time 0.315646 / 6.20588 / NA，interaction 0.497755 / 12.3984 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.202759 / 1.98205 / NA，time 0.308802 / 6.39023 / NA，interaction 0.488439 / 12.8625 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.202229 / 1.97829 / NA，time 0.31049 / 6.32626 / NA，interaction 0.487281 / 12.7679 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### frozen96

主角色 epoch 49，总参数 / 可训练参数 165416 / 140232。本模型耗时 17260.7 秒，计入继承预训练后 31997.4 秒。跨机器耗时仅供参考。
冻结三表与同频 Adaptive0 源的逐字节及优化器核验通过 3/3。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.0823803 / 3.11247 / NA，time 0.224066 / 14.5598 / NA，interaction 0.693554 / 16.2517 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.0824914 / 3.20827 / NA，time 0.21196 / 15.1517 / NA，interaction 0.705548 / 16.7706 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.084022 / 3.21607 / NA，time 0.21043 / 14.9733 / NA，interaction 0.705548 / 16.6998 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。


## day

|模型|切分|对照|inflow|outflow|accumulation_start|accumulation_end|
|---|---|---|---:|---:|---:|---:|
|width112|validation|e|NA|NA|NA|NA|
|width112|validation|stage2_96|NA|NA|NA|NA|
|width112|test|e|NA|NA|NA|NA|
|width112|test|stage2_96|NA|NA|NA|NA|
|frozen96|validation|e|NA|NA|NA|NA|
|frozen96|validation|stage2_96|NA|NA|NA|NA|
|frozen96|validation|width112|NA|NA|NA|NA|
|frozen96|validation|adaptive0|NA|NA|NA|NA|
|frozen96|test|e|NA|NA|NA|NA|
|frozen96|test|stage2_96|NA|NA|NA|NA|
|frozen96|test|width112|NA|NA|NA|NA|
|frozen96|test|adaptive0|NA|NA|NA|NA|

### stage2_96

主角色 epoch 84，总参数 / 可训练参数 164264 / 164264。本模型耗时 12540.7 秒，计入继承预训练后 12540.7 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.198236 / 2.10184 / NA，time 0.361194 / 6.06881 / NA，interaction 0.44057 / 14.454 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.225964 / 1.96817 / NA，time 0.323622 / 6.06908 / NA，interaction 0.450415 / 14.3222 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.226958 / 1.96026 / NA，time 0.323945 / 5.969 / NA，interaction 0.449097 / 14.1969 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### width112

主角色 epoch 82，总参数 / 可训练参数 223192 / 223192。本模型耗时 17550.8 秒，计入继承预训练后 17550.8 秒。跨机器耗时仅供参考。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.150136 / 1.9743 / NA，time 0.399955 / 5.67323 / NA，interaction 0.449909 / 14.886 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.172995 / 1.87037 / NA，time 0.354598 / 5.62784 / NA，interaction 0.472408 / 14.0746 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.174604 / 1.87133 / NA，time 0.355068 / 5.55877 / NA，interaction 0.470329 / 13.9481 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

### frozen96

主角色 epoch 52，总参数 / 可训练参数 164264 / 139080。本模型耗时 16124.3 秒，计入继承预训练后 42213 秒。跨机器耗时仅供参考。
冻结三表与同频 Adaptive0 源的逐字节及优化器核验通过 3/3。
- uniform 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.0764129 / 2.52287 / NA，time 0.278385 / 13.6503 / NA，interaction 0.645202 / 15.2334 / NA。
- train_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.0783332 / 2.60132 / NA，time 0.239062 / 14.1667 / NA，interaction 0.682605 / 15.306 / NA。
- validation_product 的中心化能量份额 / 有效秩 / 移除后验证流入 ΔMAE 为 space 0.0804775 / 2.62316 / NA，time 0.237658 / 14.0392 / NA，interaction 0.681864 / 15.2169 / NA。
- 验证流入置零 ΔMAE 为 nid NA，tod NA，jointhour NA，st NA，pe NA，tod_jointhour NA，st_pe NA。

## 跨频率与解释边界


A 同时扩宽 NID 与主干。B 同时改变初始化和冻结，减少可训练参数，保持 D96 推理宽度。B 与 A 也有多项差异。只有一个模型 seed，不能据此估计独立训练方差或拆分单因素因果效应。

空间、时间、交互份额以 ST 去均值后的能量为分母。component_energy 的 total_share 含均值。训练与验证的道路及历史步使用频率构成乘积测度，未覆盖格无实测解释。validation_product 仅作结构分析。CKA 比较中心化线性核，跨宽度只在相同道路索引上比较。

置零、均值、置换和移除分解项的响应不等价，非线性响应无需相加。能量和诊断梯度无法单独证明功能替代。冻结参数无训练梯度，诊断副本的局部导数仍可非零。比较联合和单表干预可评估依赖变化，现有证据不足以单独确认补偿机制或支持直接降维。

逐条件四状态、输出偏移、日期与类别、逐窗口诊断梯度及冲突见 tables/functional。原始分片、哈希和覆盖见 manifest.json，文件索引与重建说明见 tables/index.json、delivery.json。

[查找本批原件和旧提交](../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
