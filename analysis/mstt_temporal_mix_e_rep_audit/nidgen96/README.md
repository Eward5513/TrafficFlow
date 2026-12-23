# GPU1 NID16 生成位置表

入口为 [run_nidgen96.sh](../../../MSTT/run_nidgen96.sh)，批次固定为 `mstt-rep-nidgen96-gpu1-v1`。
[配置](../../../MSTT/configs/temporal_mix_e_rep/nidgen96.json)从 Temporal Mix E 母配置派生。
A/C 用带偏置线性层，B/D 用 64 维 GELU 隐层。每次前向把同一个 NID16 送入 G，
先还原道路 × 位置 × 32。C/D 在道路内部减去 12 步均值，再加独立 S。
训练首步前按当前 H 的均值设置一次 S。构造时保留 E 原有随机数消耗，新增层用隔离 CPU 种子 42。
原 base64 一次 dropout，末 32 维随后拼入。四组、四频各自独立训练，E 仅从 CPU2 读取。

## 机器与命令

在 GPU1 原 TrafficFlow 环境和当前工作树根目录使用。保留本机 DATA、OUTPUT、TMP。
先核验 findmnt 的服务器与导出及 GPU1 的挂载配置。OUTPUT 已在 CPU2 时将
TRAFFICFLOW_CPU2_OUTPUT_ROOT 和 TRAFFICFLOW_CPU2_ROOT 都设为 OUTPUT，
TRAFFICFLOW_CPU2_MOUNT_SOURCE 设为核实的 NFS SOURCE，TRAFFICFLOW_CPU2_CANONICAL
设为同一服务器及其正式根绝对路径。TRAFFICFLOW_BULK_ROOT 指同设备已有可写 scratch，
与正式训练和审计目录分开。入口不改 shell 配置。控制根为本机
`$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt-rep-nidgen96-gpu1-v1`。
状态、首份登记和每次尝试位于 state.json、registration.json、attempts/。大文件、工作日志及映射在
`$TRAFFICFLOW_BULK_ROOT/trafficflow/audits/mstt-rep-nidgen96-gpu1-v1`，训练暂存位于同根 trafficflow/tasks。

```bash
bash MSTT/run_nidgen96.sh all
bash MSTT/run_nidgen96.sh status
bash MSTT/run_nidgen96.sh stop
bash MSTT/run_nidgen96.sh resume
bash MSTT/run_nidgen96.sh resume --repair "$PREVIOUS_EXECUTION_SHA"
bash MSTT/run_nidgen96.sh retry "$DELIVERY_KEY"
bash MSTT/run_nidgen96.sh resume --redo 30min/A/replay
bash MSTT/run_nidgen96.sh verify
```

同一控制器锁只启动一次。all 可加 --gpus，首次核对两次设备清单，取可见范围和作业授权交集并冻结 UUID 上限。
每 15 秒检查空卡，要求无计算进程、至少 20000 MiB 可用，持公共 UUID 锁后复查。
控制器先记租约再交给独立会话的 worker。worker 继承任务锁和整段 GPU 锁，仅见一张卡。
所有 GPU 节点合计最多四张。CPU 节点屏蔽 CUDA，最多三路，每个 worker 六线程。
每次启动核实 CPU2 设备，保留训练暂存、发布、映射、回放、审计和复跑预算。
状态命令给出 PID、起始时间、日志、心跳及回放进度。训练按日志及 training_history.json 复核。
stop 仅停止派发，等待在途完成。重新进入时先检查活跃 PID、进程组和锁。
资源不足或探测失败继续轮询。临时文件系统错误按 60、120 秒退避，重复失败查看 attempts 和日志。
代码修复须先确认影响范围并单独提交，使用旧执行 SHA 明确迁移，保留版本记录。
恢复时不更换运行 ID。训练从有效 last 继续，权重齐全仅缺评价时调用正式收尾。
发布和交付分别沿用 task_runtime 与 experiment_delivery。retry 限本批记录键。
--redo 指定 replay、score、archive、compare 或 report 的图节点，生成新代次并更新下游，保留旧证据。

## 核验口径与交付

每频先核对五份采样、训练日、图和 scaler，按旧索引查询并核对窗口、探针、历史 E 和 C0 诊断名单。
早晚峰分别用 07–09、17–19，另存 00–06、06–10、10–16、16–20、20–24 分段。
道路十分位稳定按原节点顺序打破并列，按末步训练真值均流划分，零均流单列，正均流 1–3、4–7、8–10 为低中高。
双角色主选守恒投影后的验证流入 MAE，辅选 objective，同分取早。五采样等权、样本标准差，四频等权。
主角色验证平均差不超过 +0.010 且最大差不超过 +0.020 才列工程候选。测试只核对复现。

回放按原始批次及尾批，误差容差 atol=1e-4、rtol=1e-5，MAE 绝对差上限 1e-4。
探针每切分 128 窗，五份配额 26/26/26/25/25。权重不变，临时替换直接 NID 或末 32 维。
表的线性投影只拟合生成部分，使用自身 Z 和截距。跨路中心化谱以最大奇异值的 1e-5 为数值秩阈值。
第 1、10、30、60、90、100 轮真实首批保留裁剪前两路梯度、权重和更新。禁止额外训练。

每格通过原验收后立即发布并原位比对 CPU2 清单。独立审计在相应实验下 audit/nidgen96，
分频比较及联合产品在 audits/nidgen96 下。以每个 verified.json 核对相对文件、大小和 SHA-256。
独立审计的 replay 保存两角色 F、Z、适用 H、S、逐窗原车数量纲预测与真值，score 保存分层矩和诊断。
moments.npz 的轴为种子、分组、状态、统计量，依次为绝对误差和、平方误差和、有符号误差和、绝对真值和、点数。
配对贡献表在分频产品。联合 QC.json 和 manifest.json 索引各版原件、来源、尝试和租约。
verify 重新检查单元覆盖、进程组、租约、清单和索引。工作树只交付本批报告和实验索引行，入口不推送或提交。

联合汇总核对各格训练、双角色评价、实际代次和独立回执后，把训练、历史来源和输入准备的索引行关联到已封存的审计。
报告分别列出验证筛查、测试反例、取值范围和干预诊断。联合 QC.json 列出先完成的 40 份回执，
报告自身的第 41 份回执见交接段和实验索引。仅需修订报告时，在无在途任务且已提交修复后，
使用 `bash MSTT/run_nidgen96.sh resume --repair "$PREVIOUS_EXECUTION_SHA" --redo joint/all/report`。
该步骤只读取既有训练、评价和分频审计，保留旧版，单独交付新代次。索引保留旧版路径并标明后续代次。
新报告通过 `experiment_delivery.handoff` 绑定，手工改过的未提交报告仍受冲突检查保护。
