# GPU4 双专家预测特征与独立流入回归

研究问题是已有竞争专家的两路预测作为衍生输入时，普通时空回归器能取得怎样的结果。批次固定为
`timee_afr_expert_feature_regression_stage2_gpu4`，协议为 `afr_stack_inflow_12_last_v1`。
只在 `exp/mstt-functional-routing` 的 GPU4 工作树、得到正式执行授权后启动。实现提交没有运行结果。

## 实现计划与矩阵

由 [控制器](__main__.py) 读取 [矩阵和覆盖项](../../../MSTT/configs/afr_stack.json)，
[设计](design.py) 锁定 TimeE 父配置、实现文件、来源证据和 8 个 run ID。
Stack-C 使用 AFR v1 `ffn_competition`，实验 ID 为 `timee_stack_c_ffn_competition_inflow`。
Stack-E 使用 `head_competition`，实验 ID 为 `timee_stack_e_head_competition_inflow`。

|数据集|Stack-C run ID|Stack-E run ID|
|---|---|---|
|variable_30min_p5_p15|afr_stack_stage2_gpu4_c_30min_42_v1|afr_stack_stage2_gpu4_e_30min_42_v1|
|variable_1h_p5_p15|afr_stack_stage2_gpu4_c_1h_42_v1|afr_stack_stage2_gpu4_e_1h_42_v1|
|variable_2h_p5_p15|afr_stack_stage2_gpu4_c_2h_42_v1|afr_stack_stage2_gpu4_e_2h_42_v1|
|variable_day_p5_p15|afr_stack_stage2_gpu4_c_day_42_v1|afr_stack_stage2_gpu4_e_day_42_v1|

每格一个模型。物理版本 `independent_fcd_v1`，训练 sampling seed 42，验证和测试各 42–46。
schedule seed 核验为 42，模型初始化 seed 42。三类种子各自记录。同频仅切换专家来源。

1. `prepare` 在 CPU 上按对象验证归档与原始窗口，生成训练和验证日序列及 scaler。
2. `fit` 在单卡运行现有 MSTT trainer，封存 100 轮历史、初始化和两个最佳 checkpoint 的选轮收据。
3. `test_data` 用 CPU 重查收据后才读取测试候选、构造测试包。来源清点会预先检查测试清单和文件身份。
4. `finish` 在单卡按同一 run ID 从第 100 轮结束点继续，零次新增更新。严格重载最佳权重，独立评分、导出预测、完成监控与 run contract。保留按 loss 的次要角色供原契约核验。
5. `publish` 通过 `task_runtime.publish_result` 和 MSTT 完成检查发布完整目录。`archive` 单独检查 CPU2 挂载与正式目录，逐文件记录字节数和 SHA-256。输出根已在 CPU2，原位验收，不再复制。挂载不符时停止，不回落到本地。
6. `report` 在 CPU 上按同支持集重算、交叉检查并交付中文报告。默认全流程在各对象完成或阻断后自动汇总，缺失对象列入 QC。

## 冻结来源与时间对齐

证据固定为提交 `4eabd95b5ad916b678e283bb86032b726e1ddc64` 的
[v5 代次](../report/gpu4/timee_afr_v5_temporal_flatten_two_stage_gpu4/c38abd46e6174bf9a72980c051350e3d/)。
复用 [expert_function](../oracle_learnability/expert_function/source.py) 的来源校验和
[temporal](../oracle_learnability/temporal/cache.py) 的原始窗口核对。验证 Git 清单、50 条训练、24 条分侧审计、8 条阈值附录、选轮锁、原 C/E checkpoint SHA、修复来源和实际文件引用。
C_1h 沿用最终 56 个 v2 与 9 个 v3 日块。签名里的原路径不改，仅在读取时按角色重绑定。
`cache/<key>` 对应训练/验证，`test/<key>` 对应测试。按 split、采样、日期、字符串节点顺序和时隙检查文件与数组 SHA、原窗口序列、观测、目标和候选。缺失或错配阻断该对象，不补推理或训练。

[构造器](prepare.py) 读取 `all_sp_c.npz` 的 `x_raw` 末步观测流入、`all.npz` 的官方 `y_raw`
以及 `physical.npz` 的 `final[277*1406,2,4]`。按状态顺序取投影后 inflow，单位已经是车辆数。
始终保留专家原编号。原路由另存于验证和测试的 comparison 目录，仅供汇总。
模型不接收隐藏层、路由、raw 候选、误差、赢家标签或真实输入流量。训练进程不加载第一阶段模型或权重。

```text
Z[s,n]  = [observed_inflow, expert0_final_inflow, expert1_final_inflow]  s = 11..287
X2[t,n] = Z[t-11:t+1,n]                                              t = 22..287
y2[t,n] = true_full_inflow[t,n]
[B,12,1406,3] -> [B,1,1406,1]
```

[专用适配](../../../MSTT/data/afr_stack.py) 在原包校验后读取紧凑日数组 `[277,1406,3]` 和 `[277,1406,1]`。
每个采样只缓存一次日序列，按索引切片。首窗 TOD 11–22，末窗 276–287，目标为窗口末步。
不跨日、不跨采样、不补前缀。日期、星期和官方 `arranged_rest` 逐日核对。
每个日块 266 窗、373,996 个道路目标。按官方 20/4/5 日划分验收。

|侧|每采样窗口|合计窗口|合计道路目标|
|---|---:|---:|---:|
|训练|5,320|5,320|7,479,920|
|验证|1,064|5,320|7,479,920|
|测试|1,330|6,650|9,349,900|

各对象仅用采样 42 的训练日、slot 11–287，按通道以 FP64 累计总体均值和标准差。
每日每道路每时刻一次，每通道 7,789,240 个值，含零，零标准差阻断。冻结三通道 z-score。
目标复用共享 target scaler 的 inflow 分量，评分时对模型预测反标准化一次。
`scaler.json` 和包清单保留通道、统计量、支持数、拟合协议及输入和目标 scaler SHA。

## 独立模型和训练

`AFRStack2I` 显式绑定 `afr_stack_inflow → inflow`，经专用控制器进入 `train_task`，不加入通用 CLI 的任务枚举。
[父配置](../../../MSTT/configs/time_decomposition/tod_jointhour.json) 保持原样。
`joint_linear` 的 Linear(3,32) 与 NID 1406×16、TOD 288×8、JointHour 48×8 拼接为 64 维，
JointHour 使用小时和官方日型。基础嵌入 dropout 0.1，拼接相对位置 Adaptive [12,1406,32] 得到 96 维。
一层 TSF，时间注意力、全局空间注意力、共享 SwiGLU 176，保留残差、RMSNorm、4×24 heads、QK-Norm 和原时间 RoPE。
flatten 头保留 norm，1152 → 1。禁用守恒投影、额外监督、专家和路由。自由回归不裁剪，也不限制在两候选之间。

所有可训练参数独立初始化并全量更新。`initialization.json` 记录 state_dict 摘要及逐参数形状、数量、类型与摘要，
汇总核对同频 C/E 初始化一致。无跨阶段梯度、权重复制或冻结前缀。
采用原 AdamW 分组，lr 0.001，weight decay 0.0001，5 轮 warmup，原 LibCity cosine，初始和最小 lr 均为 1e-6，
clip 5，三项 dropout 均为 0.1。FP32，关闭 AMP 和 TF32，batch 16/32，100 轮不早停。
单状态物理 `mae_raw`。每轮五采样验证 MAE 等权平均，严格改善才替换，平局留早。训练历史索引从 0 开始，报告轮次从 1 开始。
训练时长按历史各轮总耗时含验证累计，最终评分进程另记耗时。

## GPU4 操作手册

以下命令仅供后续授权执行。在目标工作树根目录的 Bash 中使用机器已配置的 TrafficFlow Conda 环境。
确认分支、解释器、四个根和 CPU2 读写挂载。不要把父进程的 TMP 根改到 CPU2，共享 UUID 锁仍由原本机控制目录提供。

```bash
source "$HOME/.bashrc"
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
git status --short --branch
findmnt -T "$TRAFFICFLOW_OUTPUT_ROOT" -o TARGET,SOURCE,FSTYPE,VFS-OPTIONS
unset CUDA_VISIBLE_DEVICES MSTT_AFR_DIRECT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
STACK=("$CONDA_PREFIX/bin/python" -B -u -m analysis.mstt_auto_functional_routing.stage2)
B=timee_afr_expert_feature_regression_stage2_gpu4
R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
OPS="$R/operations/mstt_auto_functional_routing/$B"
```

首次启动时确认没有同批次控制器、`batch.json` 或占用的正式 run 目录。前台或独立会话二选一。
可用 `--io-jobs 1` 将 CPU 重 I/O 降到一路，GPU 派发始终按空卡动态决定。

```bash
"${STACK[@]}"
# 或独立会话
"${STACK[@]}" --detach
```

独立会话返回的 PID 和 launch 日志仅表示已创建子进程。检查最新 heartbeat、PID 启动时钟、活动阶段、等待原因和签名收据。
`status.json` 的 `gpus.visible` 记录物理编号、UUID、空闲显存、计算模式和计算 PID。
`eligible` 和 `ready` 是本轮派发前的候选卡和就绪 GPU 任务数，`active` 是派发后的活动 GPU 数。
结合 `lock_conflicts`、`recheck_failed`、`query_error` 和每个对象的 `wait` 判断等待原因。
将下方 ATTEMPT 设为 status.json 中相应 active 条目的 attempt 目录。

```bash
cat "$OPS/status.json" "$OPS/heartbeat"
ls -lt "$OPS"/launch-*.log "$OPS"/attempts
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
cat "$ATTEMPT/progress.json"
tail -n 40 "$ATTEMPT/worker.log"
cat "$ATTEMPT/receipt.json"
find "$OPS/receipts" -name '*.json'
```

`--stop` 暂停新派发，在途阶段正常收尾。等待控制器和在途进程退出，确认 `batch.json` 存在后再恢复。
以下按需要单独选用，单阶段不补上游。首次只准备可用 `--stage prepare`，已有批次必须加 `--resume`。

```bash
"${STACK[@]}" --stop
"${STACK[@]}" --resume --detach
"${STACK[@]}" --resume --stage fit
"${STACK[@]}" --resume --stage test_data
"${STACK[@]}" --resume --stage finish
"${STACK[@]}" --resume --stage publish
"${STACK[@]}" --resume --stage archive
"${STACK[@]}" --resume --stage report
# 仅取得独立产物提交授权后，重新生成并在验收通过时单独本地提交该代次
"${STACK[@]}" --resume --stage report --commit-results
```

阶段顺序见实现计划。恢复检查批次代码和环境版本、数据、scaler、参数、优化器、scheduler、RNG、epoch、选轮和上下游收据。
完成的阶段跳过，发布失败只重试相同 run ID。损坏、来源冲突或无可信断点时保留现场和阻断证据。
检查 `controller_failure.json`、`status.json`、`attempts/<key>/<stage>/<generation>/` 下的请求、日志和收据。
前台退出码 0 表示所请求阶段完成，2 表示存在阻断，3 表示已停止派发。启动或锁检查失败也可能非零退出。

### 训练封存和恢复

[恢复校验](recovery.py) 使用同批次的签名收据和相同 run ID。实现指纹不匹配的旧批次不能直接续跑。

|中断位置|同批次恢复行为|
|---|---|
|fit 尚未提交第 100 轮|按 last 的 committed epoch 截断监控，保留计数与异常。未恢复的影子 moment 窗口标记为中断。|
|已提交 epoch 99，缺 fit 收据|核对 last 中的训练封存、赢家 SHA、历史和初始化。仅安装与提交完全一致的 pending 赢家，按需补训练结束标记和封存收据。已有可信封存时可以无 last 恢复选轮。|
|test_data 已完成|核对 prepare、fit、test_data 的完整依赖链、两个验证赢家、scaler 和训练、测试包。将 `stack_selection`、相对输出根的 `stack_test_manifest` 和 `stack_test_sha256` 一次原子写入 `resolved_config.json`，已有冲突立即阻断。|
|finish 首次或部分评分后重试|有 last 时核验 epoch 99、优化器、调度器和 RNG。无 last 时要求独立封存及完整训练证据。两条路径都严格加载两套赢家，复用同身份预测，只补缺失评分、关联或验收。没有优化器更新。|
|已完成评分|复核正式 metadata、预测、监控和原 run contract，补缺失阶段收据。发布或归档失败只恢复对应阶段。|

fit 在最终 checkpoint 提交前调用 tracker 的正常结束方法，按实测最后 lag 关闭活动窗口，刷写 JSONL，
重建派生 CSV，并写入 `monitoring/summary.json` 的 `train_monitor_sealed` 状态。此时
`associations_written=false`，不打开测试数据。最终 last 保存这份摘要和训练期实测 metadata。
`training_seal.json` 将它们与历史、配置、初始化、赢家和监控文件摘要绑定，fit 选轮锁记录该文件的 SHA。
缺失可信封存依据、训练耗时或参数量时阻断。禁止使用通用 finish 或 replay 入口绕过阶段收据。

finish 保留训练 manifest、覆盖计数、耗时和资源记录。只在封存的机制记录末尾写入一次主赢家审计。
五采样验证和测试关联完成后，监控才进入 `completed`。评分进程的耗时和资源另记在
`run_metadata.json`。报告复核 100 轮 health、每轮 333 次更新、训练和验证各 5,320 窗口，
并核对 33,300 步、更新采样计划、lag 关闭记录和封存摘要。

### 资源、目录与验收

- 每 20 秒枚举全部设备，优先派发就绪的 fit 和 finish。仅选择计算模式可用、无计算进程、空闲至少 12,000 MiB 的卡。在全机共享 UUID 锁内复查同卡，子进程只暴露一个 UUID 并持锁到退出。实际并发由可用空卡、就绪任务和硬件资源共同决定，空卡释放后下一轮自动补位。
- 仅 CPU 的 prepare、test_data、publish、archive 和 report 共用默认两路重 I/O 配额。GPU 预加载、训练和评分均不占该配额。算子线程按 affinity 和 cgroup 可用 CPU 预留一个系统 CPU 后取上限 120。按可见卡、未完成对象及 CPU 阶段需求为后续 worker 留份额，每项 1–15 线程，启动前分配互不重叠的 CPU。
- 依据当前可用内存和 cgroup 取一半可用量、扣除系统保留量后的余额、768 GiB 三者的最小值。新 worker 预算 32 GiB，活动 worker 仅预留 32 GiB 与当前 RSS 的正差，另留 2 GiB。首次 CPU2 可用空间须超过 48 GiB，恢复须超过 8 GiB，派发随并发再检查，checkout 预留 2 GiB。日序列驻留内存，监控 JSONL 按大小、时间和 epoch 刷写，派生 CSV 每轮和封存时重建。
- 控制与日志在 `$OPS`。CPU2 上的 `$R/audits/mstt_auto_functional_routing/$B/<stage>/<key>/<generation>/` 保存衍生包、归档验收清单与汇总原件。子进程的 task_runtime 暂存根为 `$TRAFFICFLOW_OUTPUT_ROOT/.trafficflow-scratch/$B`。训练目录继续按 `$R/datasets/<dataset>/physical_independent_fcd_v1/MSTT/in_afr_stack_inflow__out_inflow/p5_p15/<experiment>/seed_42/<run_id>/` 发布。检查点、监控、预测和训练原件留在 CPU2。
- `report/combined/<generation>` 的审查副本交付到本工作树 `analysis/mstt_auto_functional_routing/report/gpu4/<批次>/<代次>/`。含 REPORT、QC、BLOCKERS、实验/来源/数据/模型/scaler/阶段清单、选轮锁、训练历史、汇总和逐采样及逐日配对 CSV。沿用 SHA 和分片重组清单，每片至多 89,999,999 字节。默认不提交，绝不 push。

## 指标与结论边界

[汇总器](report.py) 只比较相同日期、采样、道路和目标 slot 22–287。先按每个采样合并所有日期道路重算 MAE、RMSE 和 WAPE（百分数，含零真值，沿用原 scorer），再报告五采样等权均值与样本标准差。
汇总重新计算训练日 scaler，核对归档逐文件 SHA。仅对初始化、观测、目标和序列均一致的同频 C/E 写出
`stack_c_minus_e.csv`，按采样列出每日与合并日期的 C 减 E 指标差值。
原 fixed 专家及固定融合沿用 v5 验证锁，原路由和 inflow Oracle 从同一批物理候选复算。Oracle 只提供逐行硬选择参照。
TimeE 必须有可核对的逐行历史预测，缺口单列，不补训。旧 slot 11–287 总体数字不可直接计算提升率。

本轮评估这套离线预测特征与第二阶段回归器的实际表现。第一阶段单窗使用 12 步，串联后原观测有效历史为 23 步，
TimeE 和单阶段基线为 12 步。第一阶段还使用额外观测变量。训练日预测为样本内，验证和测试为样本外，原验证集用于第一阶段选权重。
未做 OOF，训练预测分布偏移仍可能存在，测试集也已被研究。缺少等结构仅观测、等感受野和普通非竞争预测特征对照，
无法把差异单独归因于竞争式专家学习。五次观测采样也无法衡量跨模型种子的稳定性。
