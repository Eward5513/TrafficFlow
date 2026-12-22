# GPU3 单频 Stage 2 训练后审计

本包只读已训练模型。正式入口逐阶段完成来源验收、有限复制、窗口准备、CPU 静态分析、全量归档重算、GPU 重放和中文报告。没有训练、补评、发布或替换标签的入口。

## GPU3 环境和正式入口

盘点时 GPU3 的 `.bashrc` 激活下列 conda 环境，当前 Python 为该环境的 `bin/python`，可见 Python 3.12、scikit-learn 1.9.1、PyTorch 2.6.0+cu124 的安装目录。当前 shell 未设置四个 TRAFFICFLOW 根。下列路径中，TMP 由已有全机 `trafficflow/control/gpu_uuid_locks` 定位，DATA 为现有 GPU3 输入，OUTPUT 显式指向可读的 CPU2 已发布结果根。工具不会向 OUTPUT 写入文件。CPU2 通过本机挂载访问，参数使用绝对目录。

已确认 `day/raw/k_4` 和 `day/raw/k_7` 训练失败。本轮保留 28 个来源身份，不补训或替换。两项归档缺失时，报告与 coverage 单列为 `training_failed / unavailable`。若其余来源均通过核验并完成审计，可覆盖 18 个 Stage 2 和 8 个对照，共 26 个来源、44 个 CPU checkpoint 角色、18 个 GPU 主模型和 558 个条件。day 仅在有结果的候选中按验证流入 MAE 排序。部分报告发布后仍按原 20 模型、48 个角色、620 个条件判定覆盖不足，返回非零退出码。

CPU2 共享输入下未见该版单频包。示例使用 GPU1 可读挂载中的原版本目录和控制快照。正式执行重新查找全部 28 个来源，目录存在仅是定位线索。若 CPU2 已接收原分类版本，可将 `STAGE2_CLASSES` 改为对应版本目录。控制快照不可用时去掉 `--training-status`。未探测 GPU 编号、UUID、占用、可用显存和写盘空间。示例取物理编号 0、1，按机器授权选择，也可将变量设为两个完整 GPU UUID，用逗号隔开。

```bash
conda activate /mnt/gpu2Data/tzhang174/env/trafficflow
export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/worktrees/gpu3
export TRAFFICFLOW_DATA_ROOT=/data/tzhang174/trafficflow-local/input/TrafficFlow
export TRAFFICFLOW_TMP_ROOT=/data/tzhang174/trafficflow-local
export TRAFFICFLOW_OUTPUT_ROOT=/mnt/cpu2Data/tzhang174/TrafficFlow
cd "$TRAFFICFLOW_CODE_ROOT"

STAGE2_CPU2_SOURCE="$TRAFFICFLOW_OUTPUT_ROOT"
STAGE2_CLASSES=/mnt/gpu1Data/tzhang174/trafficflow-local/input/TrafficFlow/xuancheng26/training_data_3s/shared/road_classes/temporal_mix_e_adaptive0_single_frequency_v1
STAGE2_STATUS=/mnt/gpu1Data/tzhang174/trafficflow-local/tmp/trafficflow/control/mstt_temporal_mix_e_stage2_single_frequency/status.json
STAGE2_GPU_UUIDS=0,1
module=analysis.mstt_temporal_mix_e_stage2_audit.run
id=gpu3-stage2-st24-pe8-full

python -m "$module" all --audit-id "$id" \
  --source-archive-root "$STAGE2_CPU2_SOURCE" \
  --class-root "$STAGE2_CLASSES" --training-status "$STAGE2_STATUS" \
  --gpus "$STAGE2_GPU_UUIDS" --gpu-slots-per-card 4 --gpu-batch-size 1 \
  --static-workers 20 --static-threads 5 \
  --prediction-workers 12 --prediction-threads 8 --gpu-worker-threads 8
```

`--input-root` 默认和来源根相同，取其中的 `xuancheng26/training_data_3s`。也可指定已核实的本机输入根。省略 `--class-root` 时依次在此输入根和 DATA 根查找标准版本目录。每个来源按 dataset、experiment、seed_42、run_id 完整路径识别，同一个 run_id 可能出现在不同实验。读取 `stage2_transfer/*/receipts/*.json` 和可选 `--receipts DIR`，核对 canonical 相对路径、配置和文件哈希。训练状态按 job key 读取，同 ID 核对绑定。旧失败状态不否决合格归档。历史 E、Adaptive0 使用仓库四频审计锚点。来源有歧义时在 `--run-map FILE` 指定 JSON 对象，例如 `{"30min/raw/k_4":"20261212T092211_f56c7c08"}`，仍须通过身份检查。没有按时间或测试成绩挑选的路径。

`plan` 可替换上例中的 `all`，执行源端只读验收（包括打开 checkpoint 和预测文件），在控制目录 `preview/` 写来源、逐文件清单和估算，不搬运。估算列出传输与映射窗口大小，另需预留验证预测解包、分片和运行时空间。全量运行按真实链接目标去重，逐文件核对 SHA256、大小和源变化。同一目标的本地副本间可硬链接。没有原始 FCD、训练续跑文件或其他渗透率。

## 查看、停止、恢复和汇总

沿用上面的环境和 shell 变量，每条命令可单独使用。

```bash
python -m "$module" status --audit-id "$id"
python -m "$module" stop --audit-id "$id"
python -m "$module" resume --audit-id "$id"
python -m "$module" gpu --audit-id "$id" --gpus "$STAGE2_GPU_UUIDS"
python -m "$module" report --audit-id "$id"
```

- 控制目录为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_temporal_mix_e_stage2_full_audit/$id`。STOP 停止新派发，在跑的 worker 完成后退出。resume 清除 STOP，按原参数重新发现和校验来源，可附加新的来源或资源参数。首次完整计划尚未形成时请重新用 all。代码、协议、来源或输入变化会使整个批次缓存失效。相同身份仅重做缺失或失效的分片。独立 gpu 要求原计划、固定采样、CPU 静态分解和归档核对均可用。report 只读取当前计划的已验证分片。任何未通过项目都会保留在覆盖表，整批非零退出。
- 原料在 `$TRAFFICFLOW_TMP_ROOT/trafficflow/audits/$id/{source/TrafficFlow,input/TrafficFlow,cache,workers}`。每次任务日志独立，子进程使用 runtime_env 分配的临时目录。全机 TMP 根始终不变。共享锁沿用现有 UUID 文件名。两卡只在 GPU 阶段选取并锁后复查，物理编号和 UUID 均与外层 CUDA_VISIBLE_DEVICES 取交集。每个 worker 继承控制锁和自己卡上的锁描述符，仅看到本卡 cuda:0。同卡动态补位，不重抢锁。没有空卡或显存不足时记录失败，修复后可降低 `--gpu-slots-per-card` 再 resume。
- 复制最多 2 路，公共准备 1×8，静态先 8 个历史对照再 20 个候选，最多 20×5，预测 12×8，GPU 2×4×8，报告 1×4。以上为默认上限。affinity 不足时显式降低并发或线程，准备和报告使用 `--prepare-threads`、`--report-threads`。算子变量在启动进程前设置，PyTorch inter-op 为 1，按索引读取无 DataLoader 子进程。
- 报告在本目录 `report/$id/REPORT.md`，同 ID 再汇总保留 CPU2 各代原件。工作树只更新报告与实验索引，不自动提交。以下明细均在 CPU2。manifest、sources、transfer_manifest、coverage、QC、resource_plan 记录身份、校验、运行资源与缺口。表位于 `tables/`，详细曲线及监控在 `details/<key>/`，逐组数据为 `groups/<key>/<split>/*_error.csv.gz`。class 只在本 key 内解释，hour_class 和 day_class 先时间后类。状态行的 sampling_seed 为数字、mean、std 或 pooled。相对差按差值除以对照绝对值，分母零留空。std 行的差表示两个样本标准差之差。

## 审计口径

- 矩阵由 jobs.json 校验。30min、1h、2h、day 各有 raw K4/5/7 和 row_l2 K4/5。每个模型 CPU 读取验证流入和验证目标损失各自最早最优 checkpoint，同轮按 class_time_errors 中的引用共用预测。E 和 A0 各频率仅重算一次主档案。四状态全有限样本，按日期、起止 slot、seed、节点、原尺度目标逐项对齐。相同样本、相同分母上汇总差等价于配对 MAE 差。WAPE 为百分数。分箱边界只取 seed42 训练集，右闭。目标步速度观测数单列零档并对正数取四分位，计划概率取训练目标步四分位，道路流入取完整训练日均值十分位，同值边界合并。
- ST 的 uniform、train_product 分解按各自乘积权重计算，后者取类大小比例及全部历史步 q 频率。缺轮时按完整训练窗口重建，明确不保证与丢尾批的训练完全相同。权重、未命中 q 和记录覆盖见 weights.json。PE 距离和中心化谱对应 12 个窗口位置。NID 按原 42–61 聚类种子逐次运行同一 KMeans 与平均链接共识，诊断划分只在缓存。类别曲线使用 shared/sequence_targets_12step/train 的完整 288 槽原尺度流入。
- `tables/representation_comparison.csv` 中 `inflow_scale` 使用全部 1406 条道路。`inflow_shape` 按官方 arranged_rest 分行，`day_type` 为 work（0）或 rest（1）。仅纳入该日型训练均流大于零的道路，每条道路的 288 槽曲线除以自身均值后等权计算 WSS/TSS。两种日型不合并。无训练日期时不生成该日型的形状行，报告标 NA。空样本、单路或总离散为零时份额留空，原因见 `reason`。仅一个有效类别时，份额即使为 1 也不能判断类间分离。`class_eligible_counts` 和 `class_zero_counts` 按原类号 0 到 K−1 记录有效和零流道路数，含空类。该筛选不影响 NID、预测误差或干预。
- 每个主模型完整验证重放一次，逐元素 atol=1e-4、rtol=1e-5，逐状态 MAE 绝对差上限 1e-4。从中保留 26/26/26/25/25 个窗口作为 baseline。先固定早晚高峰，再按日期、时段、日型已有配额和 seed 42 哈希打破平局。各频率独立、同频共享。另 30 个条件为五表置零、ST+PE 联合置零、四表分别三次置换、两套分解各六种替换（均值、分别去空间/时间/交互、只留空间/时间并保留均值）。JH 两日型共用小时置换。每项从原参数开始，异常也恢复。全体共 620 个逻辑条件。
- 最终 checkpoint 事后四状态嵌入梯度诊断从每 seed 再取 4 条，batch 为 1。模型 eval，单状态目标为物理 MAE(final) 加原配置系数乘 MAE(raw)，四状态平均系数 1/4 不乘进单状态范数。使用 autograd.grad 同时取五表，逐窗口六对余弦，零范数或未连接留空。训练过程的首批总梯度与 FFN 探针另列。

## 按需还原类别

空间类取原 road_class_ids[node_index]。每步时间类 q = 24 × 官方休息标记 + slot // 12，联合类 = 48 × 空间类 + q，目标步为最后一项。完整窗口索引见 `probes/<frequency>/index.csv`，只含训练 seed42 和验证、测试各五 seed。查询中的 window 是该 split 和 seed 内从零开始的 sample_index。来源未完成但原包校验通过时，查询标注 verified_input_only，已核对权重的标注 checkpoint_bound。

```bash
python -m "$module" query --audit-id "$id" --frequency 30min --preprocess raw --k 4 \
  --split validation --seed 42 --window 0 --node 0
python -m "$module" query --audit-id "$id" --frequency 30min --preprocess raw --k 4 \
  --split validation --seed 42 --window 0 --end-window 5 --node 0 --end-node 1406
```

范围为左闭右开，按 50000 行分片到临时目录 exports，单条查询直接打印 JSON。道路 ID 始终按字符串保留。
