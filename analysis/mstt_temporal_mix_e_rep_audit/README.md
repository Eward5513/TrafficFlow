# GPU4 Temporal Mix E 表征学习

批次 `gpu4-rep-w112-frozen96-v1` 在 `exp/mstt-rep_learning` 执行。新建 run ID 以 `_d112` 或 `_d96` 区分同频两组，恢复时沿用原 ID。
仅在审查通过且单独获准后启动。不要并行启动旧 GPU3 W112 队列。

## 八个任务

[原矩阵](../../MSTT/configs/temporal_mix_e_stage2_w112/jobs.json) 固定 A 的 experiment_id、验证集选出的类别和旧 D96。
[两组配置](../../MSTT/configs/temporal_mix_e_rep/arms.json) 由 `class_time_data.representation_jobs` 展开。
每行 dataset_id 为 `variable_<频率>_p5_p15`，两个独立任务共用固定标签。历史 ID 来自已提交清单，须在 CPU2 复核。

|频率|类别包|A 源|B 源|旧 Stage 2 D96|Adaptive0 best_by_inflow 及 epoch|
|---|---|---|---|---|---|
|30min|30min/raw/k_5|30min/width112|30min/frozen96|20261212T092210_083e0eb4|20261211T225222_42a57aa9 / 82|
|1h|1h/raw/k_4|1h/width112|1h/frozen96|20261212T092211_0a38136a|20261211T225222_4e6e2c79 / 78|
|2h|2h/row_l2/k_4|2h/width112|2h/frozen96|20261212T092212_f8052d00|20261211T232456_9bf33036 / 51|
|day|day/row_l2/k_4|day/width112|day/frozen96|20261212T092212_88c14baa|20261211T232456_aeea23ba / 55|

主对照 `<频率>/e` 是 [Temporal Mix E](../../MSTT/configs/time_decomposition/tod_jointhour.json)
的 `state_aux_gate_tod8_jointhour8_projected_all`，D96 含 Adaptive32。
`adaptive0` 为同频 D64 父模型，`stage2_96` 为同标签全可训练对照。三类历史来源均不重训。
不重新聚类、改标签或按 test 选包。缺少公共数据或类别包会阻塞该频两组。父权重无法验证时阻塞 B，A 可独立训练。

|组|Value / NID / TOD / JointHour / ST / PE|头数 × 头宽|K4 总量 / 可训练|K5 总量 / 可训练|
|---|---|---|---|---|
|A|32 / 32 / 8 / 8 / 24 / 8|4 × 28|223192 / 223192|224344 / 224344|
|B|32 / 16 / 8 / 8 / 24 / 8|4 × 24|164264 / 139080|165416 / 140232|

参数为预期值，运行时核对。A 全部从头训练。B 的独立 experiment_id 为
`state_aux_gate_nid16_tod8_jointhour8_st24_pe8_d96_frozen_base_single_{preprocess}_k{k}`。
显式 `class_time_parent` 绑定策略、类别 manifest 的 source、历史审计、选优 epoch、checkpoint SHA、
图、道路顺序、日历、划分、采样、schedule、scaler、训练数据及三表哈希。旧配置默认关闭。
正常初始化 D96 后，在创建 AdamW 和采集初始证据前按原 dtype 精确复制并冻结以下 25184 个参数。

- `embedding.node_embedding.weight` 为 [1406,16]，NID 哈希必须与分类源一致。
- `embedding.time_tables.tod` 为 [288,8]，按原始 slot 索引。
- `embedding.time_tables.jointhour` 为 [48,8]，按 `24 * arranged_rest + slot // 12` 索引。

Value 门控、主干、输出头和守恒投影按原 Stage 2 初始化。ST [K,48,24] 与 PE [12,8] 保持原随机初始化。
两组均无 Adaptive。类别为 buffer，保留 embedding dropout。B 不接续父训练状态。
只从本 run 的 `last_checkpoint.pt` 恢复，按配置重建冻结状态和 optimizer 分组，严格加载子模型、优化器、
调度器和 RNG。核验三表字节、grad 为 None、无优化器分组及动量、选优与末轮证据。
`monitoring/class_time` 保存初始、首批、训练轨迹和冻结证明，沿用原 transient checkpoint 清理规则。

共同协议为 AllSpC2All、independent_fcd_v1、1406 道路、12→1 末片重建。使用官方日历。
T→S→SwiGLU 176、全局空间注意力、QK-Norm、时间 RoPE、RMSNorm、展平头和 projected all 保持 E 合同。
守恒投影 hidden 32，raw 权重 0.5，consistency 0。100 epochs，batch 16/32，AdamW 0.001、
衰减 0.0001、warmup 5 后 cosine、clip 5、dropout 0.1，保持原精度。
模型和训练采样 seed 均为 42。按验证采样 42–46 平均物理流入 MAE 选主角色 `best_by_inflow`，
按原 objective 选辅助角色 `best_by_loss`。test 仅评价。

## GPU4 环境与操作

在 GPU4 的 `mstt-rep_learning` 工作树、已按该机 ~/.bashrc 配置的 TrafficFlow Python 环境中，从仓库根执行。
使用该机真实配置导出以下变量。后两项仅为本入口所需，限定在本次启动环境，勿全局改写 shell 或挂载。

- `TRAFFICFLOW_CODE_ROOT` 指当前 checkout，未设置时 launcher 取自身仓库根。
- `TRAFFICFLOW_DATA_ROOT` 和 `TRAFFICFLOW_OUTPUT_ROOT` 需映射到 CPU2 正式根。
  输入在 `xuancheng26/training_data_3s`，发布在 `xuancheng26/training_results_3s/datasets`，
  保留 physical、模型、输入输出、观测、实验、seed、run 层级。
- `TRAFFICFLOW_TMP_ROOT` 保持原机值。必须已有 `trafficflow/control/gpu_uuid_locks`，与其他调度器共享。
- `TRAFFICFLOW_BULK_ROOT` 指已存在、可写、位于 CPU2 的独立 scratch，避开输入和正式结果子树。
  `trafficflow/tasks` 接收训练暂存，`trafficflow/audits/gpu4-rep-w112-frozen96-v1` 存放控制记录、
  日志、临时文件、小包快照、共享 mmap、审计分片、查询导出及完整报告原件。
- `TRAFFICFLOW_CPU2_CANONICAL` 填经 CPU2 配置确认的 `服务器:/正式根绝对路径`。
  服务器拼写须与 GPU4 的 NFS source 相同。preflight 用 findmnt 和真实路径还原服务端位置，
  校验 NFS/NFS4、主机、分支、设备、权限、容量和 inode。此入口要求输入和输出解析到同一正式根。
  无法核实则阻塞，禁止回落本地。历史源及输入原位核验，小包可从原包、旧快照或已提交分类包按 SHA 恢复。

```bash
bash MSTT/run_temporal_mix_e_rep_gpu4.sh all
bash MSTT/run_temporal_mix_e_rep_gpu4.sh status
bash MSTT/run_temporal_mix_e_rep_gpu4.sh stop
bash MSTT/run_temporal_mix_e_rep_gpu4.sh resume
bash MSTT/run_temporal_mix_e_rep_gpu4.sh report
bash MSTT/run_temporal_mix_e_rep_gpu4.sh query --source-id 30min/frozen96 --split validation --seed 42 --window 0 --node 0
```

首次 all 可附加 `--gpus 0,1` 或物理 GPU UUID 逗号列表，取与 CUDA_VISIBLE_DEVICES 的交集。
all/resume 脱离终端，PID 仅表示已交给控制器。查看 status 及批次 control 的日志、settings、matrix、
state、plan、resources、archive 和 receipts。stop 停派并等待在途任务安全结束。resume 核对代码、
环境、路径、固定身份与分片内容，复用同一 run，按缺失阶段续训、收尾或发布。正常结束后以
task_runtime 和 run_contract 验收，在 CPU2 原位核对全文件清单，另记 archived_on_cpu2。
report 仅汇总已验证的分片。query 查已交付分类映射，可用 `--road-id` 代替节点下标，范围终点
`--end-window` 和 `--end-node` 不含端点。控制器退出 0 完整、2 已停、3 部分、4 阻塞，其他错误见失败记录。

每约 15 秒探测授权设备，训练和最终评估每空闲卡一路，最多 8 路，每路至多 12 线程。
按 affinity、cgroup、可用内存和 I/O 压力下调。128 核时预算 112，包含控制器。预检两路哈希，
分阶段执行公共准备 1×8、静态 20×5、预测 12×8、GPU 16×6、汇总 1×6。限制 BLAS 和 torch，
interop 1，训练使用原数据加载方式。训练、收尾与发布达到终态后进入审计。GPU 审计 batch 1，
默认每张空闲卡最多两路，显存不足降为一路。记录内存、swap、OOM 与 NFS 计数。

## 审计与交付

每频五源，同频同角色、split、seed、窗口、目标配对。完整计划含 20 来源、40 角色、400 组预测与
80 组角色和切分的回放。相同 epoch 核对模型内容后复用计算。验证 probe 对照旧清单，测试按同一规则
另行预定。每个切分按 seed 固定 26/26/26/25/25 个窗口，梯度每 seed 4 个。完整回放先对齐存档，
再做零化、均值、置换、联合移除、类别或小时交换、分量干预和无 optimizer 副本上的诊断梯度。

- 物理单位四状态、总量、raw/final、采样均值与样本标准差，按道路、类别、小时、日型、时段、
  slot、观测数、流量、目标及 schedule 分层。差值取候选减参照，相对值除以参照绝对值，分母为零留空。
- 表几何、谱、有效秩、中心化线性 CKA、PE 位置变化、ST 轨迹及均值、空间、时间、交互分解。
  所有道路在每个历史步同时出现，实测权重等于道路类别频率与时间频率之积。
  分别记录均匀、训练和验证权重，检查双边中心化、重构及能量闭合。验证权重仅用于结构分析。
  无支持、无历史字段或不可比项记 NA。训练梯度与 diagnostic_gradient 分开解释。
- A 相对旧 D96 同时改变 NID 和主干宽度，B 同时改变初始化与冻结。B 与 A 存在多项差异。
  冻结减少可训练参数，保持推理宽度。五个抽样 seed 无法估计独立训练方差。
  不凭交互能量或局部梯度单独推断补偿、可压缩性或因果效应。

最终目录为本 README 旁的 `report/gpu4-rep-w112-frozen96-v1/`。先保存明细再生成 REPORT.md、
summary.json、coverage.json、QC.json、manifest.json、sources.json、probes、classification、tables 和
delivery.json。tables/index.json 列出字段与行数。训练、发布、归档、历史覆盖、十二项冻结证明及各审计
状态分别统计。任何必需检查失败或被阻塞均不得报完整。大文件按 delivery.json 的 parts 顺序在 CPU2
逐字节拼接，校验各片及整文件大小与 SHA-256。每片不超过 90,000,000 字节。仅交付审计结果，
不提交训练 checkpoint、完整预测或缓存。执行授权后另行核对文件与新增 blob 大小，单独提交本批结果。
入口不自动提交或推送。
