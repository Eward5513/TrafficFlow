# CPU2 冻结时间表征 E 的空间注意力审计

本包只读四个 `tod_jointhour` 的 best checkpoint。运行环境沿用仓库四根目录和当前 Python。需要 PyTorch、NumPy、scikit-learn、threadpoolctl、pandas、matplotlib 和支持 OpenMP 的 g++。无训练、梯度、参数写回或 CUDA 调度。

## 执行与恢复

在 CPU2 的 dev/cpu2 工作树根目录执行。默认 audit ID 为 `cpu2-e-attention-matrix-factorization-20261212`。

```bash
python -m analysis.mstt_attention_matrix_factorization_audit --plan
python -m analysis.mstt_attention_matrix_factorization_audit --run --cpu-budget 120 \
  --light-workers 24 --light-threads 5 --extract-workers 12 --extract-threads 8 \
  --heavy-workers 8 --heavy-threads 15 --batch-size 1 --random-seed 42
python -m analysis.mstt_attention_matrix_factorization_audit --status
python -m analysis.mstt_attention_matrix_factorization_audit --resume
python -m analysis.mstt_attention_matrix_factorization_audit --report-only
```

每条命令单独使用。长任务建议在 tmux 中运行。初次执行可以用 `--through train_validation_capture` 或 `--through validation_geometry` 停在阶段边界。随后用 `--resume` 继续，只有正式报告核验成功才能完成。批量固定为 1。配置由 `configs/default_cpu2.json` 提供，另一个参数网格应使用新的 `--audit-id` 和 `--config`。诊断标记 `--allow-incomplete` 强制结论不完整，不能跳过输入和覆盖硬检查。

- `--artifact-root` 默认为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/audits`。每个 ID 下有 owner.json、status.json、progress.jsonl、plan.json、receipts.json 和 tasks。进度按阶段重置，短阶段可能没有 20 秒采样。receipt 记录进程峰值 RSS。活跃进程各自峰值之和只用于容量规划。
- `--report-root` 默认为本包的 `report/cpu2`。可提交结果位于 ID 子目录。报告末尾的 ARTIFACT_MANIFEST.json 引用本机 inventory.json 以索引大文件。超过体积预算的 CSV 以同名 .gz 保存。分析正文提及的表名省略压缩后缀。
- 先检查 tmux 和 status.json。协调器使用独占文件锁。崩溃后不删除旧目录，收据核验成功才重用，改变计算源码会产生新的阶段路径。损坏、身份冲突或冻结冲突要求检查原因并隔离旧版本。未完成分片的 .partial 不参与汇总。恢复时要重新散列已完成的文件，大缓存核验也需要时间。
- `--report-only` 要求已经有完整运行收据、冻结清单和成本产物。它只重建小表和报告。ID 原始文件保存实施前 parent，计算代码按阶段在 RUNTIME.json 中记录，发布提交可用 `git log -1 -- analysis/mstt_attention_matrix_factorization_audit/report` 定位。

## 样本、测量与矩阵语义

`identity.py` 校验旧报告、固定配置和 checkpoint 的 SHA256、原始归一化字段、官方日历、图与节点顺序、输入与目标 scaler。四频率先求共同目标槽，再从当日 NPZ 中取实际行。train 只用 seed 42，validation 和 test 各有五个观测 seed。每个日期和 seed 的三个时段完整配对。所有 MAE 均为分层窗结果。训练流量层来自 train_fit 的每条道路全量标签均值三分位，观测层来自末步原始 inflow。

`capture.py` 用生产 CPU 加载器和 predict_with_aux 捕获残差、QKV 与原生 AV。仅在本实例的空间 out_proj 输入端执行恒等替换。正式 replay 逐位置、逐头组装 context，再重跑原 out_proj、残差、FFN、可选 IO gate、flatten 和带新权重的守恒投影。当前 E 固定为 global、QK-Norm、无空间 gate。恒等门失败直接阻断，不能将产生误差的缓存当成基准。零空间对照旁路整个空间更新，不赋予虚构的概率矩阵。

`bases.py` 以 FP64 等权累积 12 个均值，按频率和头独立用位置 0、5、11 计算左右协方差、半月分割稳定性及 snapshot PCA。后者仅建 180×180 Gram 矩阵。KMeans 输入为全训练均值的行或列，不标准化，n_init=5。随机对照保留组大小。基底与投影采用 FP32 存储，PCA 常数与训练均值共用。UV 的常数是对应历史位置的训练平均 core。PCA 模式数不限制矩阵秩。

`spectra.py` 对四个视图用 torch 实现高斯随机范围搜索和 QR 幂迭代，按精确锚点逐类选择求解设置。完整谱的 effective rank 使用奇异值占比，能量和稳定秩使用平方。近似谱最多 128 维。精确谱锚点与常规几何分开记录。分解前缀跨预算共用。

`decompositions.py` 中 NMF 将 A 乘 N 再用 sklearn CD，主设置 nndsvda，训练锚点另用两次 random。PCP 用 Lin、Chen、Ma 的 inexact ALM 和完整 SVD 的奇异值软阈值。停止依据为相对原始残差，另存对偶残差。L+S 是重建校验，SVD 残差 TopK 是独立方法。支持索引按原生列编号破同值。稀疏成本按 FP32 权重和 int32 索引，组标签与共享基底按一次性资产另计，实际 PyTorch 索引可用 int64。对矩阵误差、AV、分头输出投影和整个输出投影分别计量。TV 和集中度只对合法概率给出。C++ 逐行统计按非负 FP32 的字节基数排序，临时动态库在本机 TMP 编译。

`selection.py` 先在 validation seed 42 的最后一步全网格筛选。每族最小 MAE、最小合格预算或最小 AV 误差、最大预算各选一条并去重。全历史都不合格时测完余下预算。再取最小合格预算和最小 MAE，用五个 seed 复核，连同对照冻结后才提取 test。机制代表按五 seed 验证 MAE 锁定。交换只在同频率、同头、同位置的公共基底内进行。早晚互换，平峰取早峰，跨日期在同 split 循环。single_history_all_heads 的位置 11 与 last_history_all_heads 共用一行。

每个分片的 rows.json 存原始与最终四状态指标、固定尺度物理检查、分层和每窗误差。每窗 JSONL 按行与 .f32 对应，后者形状为 [记录数,1406,4]，四列为 A 行绝对误差、AV 行绝对误差、AV 行相对误差、余弦。零向量余弦为 NaN。分位顺序为 0、25、50、75、95、99、100 百分位。窗口 .pt 按候选及 (t,h) 保存增量 context，复用的行留在先前阶段。图的原生和冻结排序共享窗口，128×128 块平均仅供显示。所有计算使用完整 1406 条道路。

主判定使用日期等权 projected inflow MAE 相对变化。总体不超过 1%，最差日期、高流量和无观测层不超过 2%。物理判定逐窗同时约束 raw 和 final，计数不能增加，违反幅度均值及守恒误差按训练尺度容差检查。日期等权变化和均值之比各列保存为小数。阈值是描述性标准。冻结后仍未收敛的结果只用于诊断。事后分解依赖完整 A，不能据此推断部署加速。
