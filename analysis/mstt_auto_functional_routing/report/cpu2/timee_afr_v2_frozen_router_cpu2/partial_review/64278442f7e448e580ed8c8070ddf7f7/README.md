# CPU2 冻结专家、独立路由分类与 AFR 补充审计

主入口为 `frozen_run`，协议为 `frozen_train_router_v2`。完整批次依次盘点并固定方案、执行 CPU 冻结前向、训练独立分类器、回放固定候选、独立核验并归档主报告。只有主 QC 通过且交付成功后，all 才执行旧留日审计并生成综合报告。下文命令供获准正式执行时使用。本文不提供实测结果。

## 在 CPU2 启动主实验

使用交互式 Bash 加载本机环境。非交互式 Bash 可能在 .bashrc 中提前返回。该机默认代码根指向其它工作树，必须在当前会话重设。当前核对到的解释器为 `/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python`。数据和输出根均为 `/data/tzhang174/TrafficFlow`，临时根为 `/data/tzhang174/trafficflow-local/tmp`。先在正确的 `exp/mstt-functional-routing` 工作树设置变量，查询或恢复时也用这段。

```bash
source "$HOME/.bashrc"
cd /mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-functional-routing
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset MSTT_AFR_DIRECT
PY=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
B=timee_afr_v2_frozen_router_cpu2
O="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/$B"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/$B"
AFR=("$PY" -B -u -m analysis.mstt_auto_functional_routing.oracle_learnability.frozen_run
  --source-batch timee_afr_v1_gpu4 --batch-id "$B" --workers 8 --threads 15
  --cpu-limit 120 --memory-gib 384 --worker-gib 48 --forward-batch 4)
git status --short --branch
printf '%s\n' "$PY" "$TRAFFICFLOW_CODE_ROOT" "$TRAFFICFLOW_DATA_ROOT" "$O" "$T" "$G"
```

完整流水线的前台命令为 `"${AFR[@]}" --stage all`。长时间运行可改用以下后台命令，只启动一次。

```bash
mkdir -p "$T"
LOG="$T/launch-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup setsid "${AFR[@]}" --stage all </dev/null >>"$LOG" 2>&1 &
printf 'launcher=%s log=%s\n' "$!" "$LOG"
```

查询控制器、原始报告位置和日志。setsid 可能另起进程。以 status.json 的 pid、created 和 start_ticks 为准，核对 ps 和 /proc 的第 22 字段，间隔约 20 秒观察 time 和 heartbeat 更新。退出后留存的状态文件不能单独证明进程存活。旧审计另有独立的 status.json。

```bash
cat "$O/status.json" "$O/heartbeat"
PID=$(awk '/^  "pid":/ {gsub(/,/, "", $2); print $2; exit}' "$O/status.json")
ps -p "$PID" -o pid,lstart,etime,nlwp,rss,time,cmd
awk '{print $22}' "/proc/$PID/stat"
tail -n 30 "$T"/launch-*.log
find "$O/operations" -name worker.log -printf '%T@ %p\n' | sort -nr | head
cat "${O}_legacy_lodo/status.json"
```

主实验、附录、综合报告各自保留状态。先看本次 `status.json` 的 packages、session 与 generation，以下独立状态文件保留各阶段最近一次记录，未运行的阶段可能没有文件或仍指向早前代次。status_main 和 status_combined 的 raw 指向 CPU2 原件，包括未通过 QC 的部分报告，archive 指向已交付的工作树目录。附录 status_audit 的 product 指向原件清单，main 标明对应主报告代次。

```bash
cat "$O/status_main.json"
cat "$O/status_audit.json" "$O/status_combined.json"
find "$O/operations" \( -name first_validation_day.json -o -name replay_failure.json -o -name reason.json \) -print
find "$O/reports" "${O}_legacy_lodo/sessions" -name QC.json -print
find "$G" -name QC.json -print -exec cat {} \;
```

用 `touch "$O/STOP"` 停止派发。活动前向完成当日，分类器完成当前 epoch 或增树段，评估在日边界退出，正在汇总的任务和旧审计已派发任务排空。等 reason 为 stopped 且进程退出后再恢复。异常退出没有 STOP 时直接恢复。锁由控制器与多层子进程共同持有，仍在排空时重新启动会遇到锁冲突。

```bash
if [ -f "$O/STOP" ]; then mv "$O/STOP" "$O/STOP.$(date -u +%s)"; fi
LOG="$T/launch-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup setsid "${AFR[@]}" --stage all --resume </dev/null >>"$LOG" 2>&1 &
```

只恢复主实验时使用第一条，包含 extract、fit、evaluate、主 QC 与独立交付，到此退出。若主包已通过，只补附录并汇总时使用第二行。audit 和 report 会校验主实验收据，不执行主干或拟合。audit 要求已有合格主包，report 可以从有效前置评分重新生成主包，不自动启动 LODO。首次从空目录启动 main 可以省去 --resume。

```bash
"${AFR[@]}" --stage main --resume
"${AFR[@]}" --stage audit --resume && "${AFR[@]}" --stage report --resume
```

其它单阶段补跑命令如下。缺失的前置依赖记为 blocked，需先恢复所属阶段。evaluate 完成后自动汇总并交付主报告。旧子批次名称为 `timee_afr_v2_frozen_router_cpu2_legacy_lodo`。

```bash
"${AFR[@]}" --stage extract --resume
"${AFR[@]}" --stage fit --resume
"${AFR[@]}" --stage evaluate --resume
"${AFR[@]}" --stage audit --resume
"${AFR[@]}" --stage report --resume
```

## 主实验数据与身份

- 来源为提交 `171b2828ff62a4937af7378e52852ba6f42be7a9` 的 AFR 清单。原 job 原样哈希，核对 canonical relative 和 run_id 后在 CPU2 解析路径。C 为共享 128 加两个 24 维 FFN 分支，E 为共享 FFN176 加独立预测头。各在 30min、1h、2h、day 的 variable 数据上保留 seed 42 的 best_checkpoint.pt，按五个验证采样的平均流入 MAE 选定。核对配置、训练历史、选中轮次、原件 SHA 和冻结参数摘要。训练完成后选定并冻结的专家快照可能早于末轮。无需恢复清理掉的 last，也不切换至 best-by-loss。
- 各权重按原清单和 split_manifest 分别处理 train42 的 20 日、validation42–46 每采样 4 日、test42–46 每采样 5 日。每个对象 65 个日块，三侧各 7,789,240、7,789,240、9,736,550 行。日内索引为 (目标 slot−11)×1406+原节点位置，目标 slot 为 11 至 287。以日期、目标 slot、字符串道路 ID 配对物理目标，另记 split 和 sampling seed。20 个训练日无需连续。完整保留零流量与所有道路。五采样共享日期和目标。
- 前向前先核对归档、模型配置与历史训练输入。按原训练顺序对 train42 的 all_sp_c、all 文件逐日取 SHA，分别记录 checkpoint 的 data_file_sha256 和本机计算值，严格相等才继续。文件 SHA 与设备、inode、大小、mtime、ctime 一起记录在 train_inputs.json，读取和写分片前后检查源文件状态，沿用已验证哈希。每个模型先执行原清单首个 validation seed42 日块。当天就是正式缓存，核对通过后独立推进其余块，不再重复该日前向。最终清单按原 train、validation、test 顺序写出。进度中的 completed_days 与 windows 只计已通过的日块，current_windows 单列在途窗口。首块记录耗时、实测前向窗口吞吐、RSS、线程数、是否复用及 QC。
- 仅构建 CPU 模型，严格载入归档权重，eval、冻结参数、inference_mode。默认按 4 窗口前向，每个窗口只算一次，三方法复用。可在上方数组调整 `--forward-batch`（1 到 277，须考虑注意力内存），恢复和后续单阶段命令沿用同值。变更会改变提取签名，需要重新核对首日并重新提取，不能借用旧 batch size 的复现结论。只读 hook 直接取 router 输入，并对照 C 的 ffn_norm 或 E 的 head.norm 沿时间轴取均值。仅 mean96 float32 可进分类器。日块的 x 是末步观测流入、速度、计数。y、raw、final 遵循共享状态顺序。其余列包括原 logits、route、fixed、两支 loss、流入 error、delta、production、exact、inflow、task 与 inflow 的 tie 和 near。键、标签、候选和观测字段不拼接为分类输入。
- production 复用原 float32 四量 final MAE 加 0.5 倍 raw MAE，绝对损失差 ≤ 1e−6×(1+两损失绝对值最大值) 则取 fixed bit。exact 为精确最小任务损失，inflow 为 float64 物理流入绝对误差最小，精确平局都取 fixed。两类 near 分别用自身损失或误差按同一相对公式计算。原 LODO 的 P1 仍拟合 exact。
- 验证、测试与原候选逐日逐采样对齐。目标、末步观测、固定 bit 完全相等。raw、final、loss、logits 逐值上限为 5e−4 + 2e−5×原值绝对值。分日和分采样的各状态 final MAE、整体 final/raw MAE 与 objective 均用 atol=rtol=1e−5，历史路由干预重放沿用原容差。仅允许原 logit 间距不超过两项实测扰动绝对值之和加 1e−6 的路由翻转。生产标签变化须有一侧 near，或原间距不超过两项扰动绝对值之和加原 near 阈值。分别记录最大差、越界数、路由翻转、赢家翻转、near 状态变化。超限保留失败证据，阻塞该对象。
- 审阅 replay_qc.csv、replay_by_seed.csv 时，gpu 表示历史 GPU 候选与历史 argmax，cpu_same_route 表示 CPU 候选沿用同一条 GPU route，cpu 表示 CPU 候选和 CPU 实际 argmax。三者各自按原指标门槛对照历史值。部署 MAE 差等于同路由 MAE 差加在 CPU 候选上换路由引起的平均有符号代价。另列翻转行的绝对代价之和及最大值、两侧 margin、各自常数专家 0/1、fixed bit 和流入 Oracle，分采样表还记录两侧各自按完整验证集选择的固定专家。低 margin 只解释离散翻转。实际部署误差超限仍阻塞，需人工判读 replay_failure.json 或 seed_replay.json。此时不改变阈值或替换部署路由。

## 独立分类和固定评分

先写 classifier_plan.json。每个对象依次独立初始化 linear96、mlp96、hgb96，共 24 个槽。只用全量 train42 无权 CE，seed 42，原始 mean96 不变换。拟合进程只获得 train/validation 分片视图。test 在提取阶段封存，模型与对照锁定后才能评分。

|方法|固定配置|完整评分和早停|
|---|---|---|
|linear96、mlp96|Linear(96,2) 或 96→16→SiLU→2，float32，Adam lr=.001、weight_decay=.0001，batch 16384|每 epoch 按种子打乱日块和块内行，每行一次，保留尾批。10 至 50 epochs，耐心 8|
|hgb96|sklearn HistGradientBoostingClassifier，log_loss，学习率 .1，深度 4，15 叶，每叶至少 500，128 箱，L2=1，无类别权重和类别特征，random_state=42|warm_start，同序全量矩阵每次增加 5 棵树，关闭内部早停和验证切分。20 至 50 棵，耐心 3 次检查|

每个检查点以固定参数重评完整训练和验证。验证 BA 和流入 MAE 各维护一个实质改善锚点，累计严格超过 .0001 和 .00001 才分别清零耐心。所有可定义指标均耗尽耐心才早停。实际最优值每次严格改善即独立序列化，并列保留最早。budget_limit 表示达到预算上限。每个采样支持相同，全验证 MAE 等价于五采样等权平均。两快照共用轨迹。按 BA 选分类证据，按流入 MAE 选部署证据，预选方法只比较后者，平局依次取 linear96、mlp96、hgb96。

train 整侧单类记 degenerate_target，常数决策单列，不计二类拟合。仅验证单类时按 MAE 选择，BA 不可选。决策按概率 argmax，平局取 0。类别缺失时 BA、AUC 留空，CE 取真类概率的负对数，概率下限为 float64 最小正正规数。无概率的硬规则不报 CE。AUC 对 production 全体及日采样块计算。分类表包含三种赢家各自的 all、排除精确平局、排除 near 三套混淆矩阵。

多数类取 train，固定专家、按 .05 网格取专家 1 权重的四状态共用凸组合、流入 gap 上四分位均取完整 validation。高 gap 严格超过该边界。另列均值、原路由和两种事后 Oracle。B/D 随机对照与 Base 仅引用同日同采样历史验证与测试指标，train 留空。误差差值均为当前减对照。硬路由逐行检查流入误差等于最小误差加 abs(e1−e0)×错选流入赢家指示量。兑现率为 (固定−当前)/(固定−流入 Oracle)，空间 ≤ 1e−10 留空，不截断。pooled 使用总混淆矩阵、总平方误差、总绝对误差和总目标绝对值，WAPE 为百分数。day_macro 为先合并同日采样再跨日平均。按日配对解释，不能把道路行当独立实验。原 test 已查看，仅作后验探索。结论限于本批快照、mean96、标签和预算。

## 资源、恢复与交付

- 新阶段最多 8 个模型 worker，每个 15 个算子线程，Torch inter-op 1，无 DataLoader 子进程和嵌套并行。控制器与 worker 共用最多 120 个逻辑 CPU，worker 之间 affinity 不重叠。旧子协议按下文四阶段串接。根据 affinity、cgroup v2 祖先额度和可用 RAM 下调。保留有效总内存 20% 与 64 GiB 的较大者，同时最多使用可用量一半。默认总预算 384 GiB，预留控制器 1 GiB，单新 worker 上限 48 GiB，默认实际分配 47.875 GiB。在进度保存及收据处检查峰值 RSS，属于分配与采样检查，无内核硬隔离。旧协议的 RLIMIT_AS 仅限旧子进程。HGB 的 train 矩阵约 2.99 GB，另需验证矩阵、float64 副本、分箱与工作缓冲。
- 启动按清单估算。八对象共 202,520,240 行，mean96 约 77.77 GB、监督与候选约 28.56 GB、六份快照决策上限约 20.66 GB、旧临时缓存约 45.43 GB。另预留输出 32 GiB、临时 16 GiB、工作树 16 GiB，按文件系统合并后增加 20% 余量。输出和临时同盘约需 250.3 GiB，工作树约需 19.2 GiB。重启也按完整预算检查。CPU2 无需同盘再备份。
- O/operations 每次尝试保存独立清单、方案、选择锁、请求、进度、日志、收据和 resources.jsonl。状态记录 PID、启动身份、线程、RSS、CPU 时间、IO 和等待原因。ETA 按已完成工作估算，训练按当前方法距上限估算。O/state 只索引带签名收据。提取签名包含原件身份、数据与模型代码和 schema，按日期原子保存并复核 SHA。拟合绑定数据集、实现、版本和方案，从最近完整 epoch 或增树段恢复模型、优化器或树、随机状态、曲线、锚点和耐心。评估绑定选择锁和指标实现。旧审计与汇总报告单独签名。仅改分类器可复用特征，仅改汇总可复用训练。批次 protocol.json 锁定原清单和科学方案，features 下每个对象的 source.json 锁定源身份。发现协议、原始文件身份、checkpoint 或已签名任务身份冲突时停止对应对象，保留现场供复核。禁止以本机新算的 SHA 修改旧证据。
- `--resume` 仅在所选阶段修复本批次自有产物。失败索引与原因保留在当前尝试下的 failed 子目录。上级清单和实体文件通过校验时，可恢复损坏的日块或训练步索引。分片检查完整文件 SHA、日期和行覆盖、字段 shape 及 dtype。坏日块使用新文件名重算，再按原顺序写独立代次清单。分片身份变化会使该对象下游失效。只修复清单而分片及拟合视图内容未变时可复用拟合。
- 分类器每个完成的 epoch 或增树段各有带 SHA 的独立收据。latest.json 损坏时按轮次从新到旧查找。校验方法、数据和协议签名、状态文件 SHA、模型、Adam 或树轮数、随机状态、历史、耐心与两个适用的最佳快照。缺少可信完整状态时只从头拟合受影响方法。新历史文件与选择锁各有生成 ID，旧收据、模型、锁及评估代次保留。新锁要求重新评估。损坏的评估或报告按对象或包生成新代次。恢复不自动修补历史源或放宽科学 QC。
- O/features、classifiers、evaluation 保存原始 NPZ、训练状态、快照和逐样本概率与路由。O/reports/main 和 O/reports/combined 各按签名及代次保留原件。退出 0 表示所选步骤完成，2 表示存在缺口，3 表示排空，启动与全局身份异常另行非零退出。主结果在 `$G/main/<generation>/`，综合结果在 `$G/combined/<generation>/`。各包只在自身 QC 通过后交付，已有同代目录须校验一致。主包不要求附录。关键提取、拟合或评分失败时保留可用指标、24 槽状态、BLOCKERS.md 和部分主报告，all 不派发旧审计。按预定规则完成的单类退化可以通过。附录失败不影响已交付主包，综合 QC 仍有缺口。
- 两种包都包含 REPORT.md、QC.json、BLOCKERS.md、运行说明、输入和 checkpoint 清单、数据与决策分片 SHA、分类计划和选择锁、训练曲线、快照与停止表、first_validation_day、重放 QC、classifier_metrics、metrics_by_day_seed、confusion_matrices、route_regret 和 resources。合格的综合包另含完整 legacy_validation_lodo_v1 附录。附录采用原始历史候选与独立日期限制，不参与主实验选择。分片与独立产物提交方法见文末。程序不提交 Git。

---

# 旧独立子协议 legacy_validation_lodo_v1

以下限制和独立启动命令仅适用于旧验证四日 LODO。主批次会在固定评分后自动运行该子协议，无需另启。

核心问题是合法输入能否预测**有价值的条件损失差**。若两个专家仅覆盖同一目标分布的高低残差，事后 Oracle 仍能很强。这里不更新模型或原路由器，不调用 MSTT、Torch、CUDA、GPU4 的调度和恢复代码，不回放主干。统计拟合与评分只在正式启动后发生。

## CPU2 启动

在 CPU2 的交互式 Bash 中进入本研究工作树。该机的非交互式 Bash 可能提前退出 `.bashrc`。在交互式会话执行以下整段，环境仅对本会话及子进程生效。确认当前分支为 `exp/mstt-functional-routing`。不要直接使用 bashrc 里的默认代码根。

```bash
source "$HOME/.bashrc"
cd /mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-functional-routing
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
PY="$CONDA_PREFIX/bin/python"
B=timee_afr_v1_oracle_learnability_cpu2
R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
O="$R/audits/mstt_auto_functional_routing/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/$B"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$B"
AUDIT=("$PY" -B -u -m analysis.mstt_auto_functional_routing.oracle_learnability.run
  --source-batch timee_afr_v1_gpu4 --batch-id "$B"
  --base-workers 4 --base-threads 8 --describe-workers 16 --describe-threads 7
  --probe-workers 8 --probe-threads 15 --report-threads 12
  --cpu-limit 120 --task-gib 16 --probe-gib 32 --memory-gib 384)
git branch --show-current
printf '%s\n' "$PY" "$TRAFFICFLOW_CODE_ROOT" "$TRAFFICFLOW_DATA_ROOT" "$O" "$T" "$G"
```

正式前台启动一次即可完成证据核对、描述、探针、报告和合格产物的本地归档。

```bash
"${AUDIT[@]}" --stage all
```

也可以用下面的独立启动命令替代前台命令。日志单独放在批次临时目录。新终端查询或恢复前先重设上方环境和变量。

```bash
mkdir -p "$T"
LOG="$T/launch_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup setsid "${AUDIT[@]}" --stage all </dev/null >>"$LOG" 2>&1 &
printf '%s\n' "$LOG"
```

查询进度、最近收据、拟合进度和最终文件。前台运行时没有 launch 日志。每个 worker 的 stdout/stderr 都写入自己的 worker.log。

```bash
cat "$O/status.json"
ls -lt "$O/state" "$O/sessions"
find "$O/sessions" -name worker.log -print
tail -n 25 "$T"/launch_*.log
cat "$G/QC.json" "$G/BLOCKERS.md" "$G/REPORT.md"
```

暂停只停止派发。正在执行的整个任务会安全收尾。等待状态变为 stopped 后再恢复，异常退出没有 STOP 时直接执行恢复命令。

```bash
touch "$O/STOP"
```

```bash
if [ -f "$O/STOP" ]; then mv "$O/STOP" "$O/STOP.$(date -u +%s)"; fi
"${AUDIT[@]}" --stage all --resume
```

`--stage base|describe|probe|report` 表示执行到指定阶段，包含其依赖。已有批次须带 `--resume`。每次启动在 O/sessions 下写独立 plan.json、按任务保存 request.json、worker.log、out 和原子 receipt.json。O/state 是成功任务的索引，O/status.json 的 report 给出本次原始报告目录。失败不覆盖之前的尝试。返回 0 表示所选阶段完成，2 表示有缺口，3 表示已暂停。启动、锁冲突或全局证据错误会非零退出。批次锁由控制器和子进程共同持有，父进程中断后仍须等活动 worker 退出。恢复按任务复用，未完成任务整项重做。

完整核验以原 marker 和入库 SHA 为准。复用检查代码、方法、环境版本、依赖收据、源文件路径及大小、inode、mtime、ctime、缓存和输出全文件 SHA。变更会使对应结果与下游失效。当前实现对包内源码或 README 的变化采取保守的全阶段失效策略。已归档的另一代文件不会被替换，改变方案重新审计用新 B 并重设上方变量。不要删除旧收据或改写原始证据。

## 输入和资源

- 原批次只读。核对 Git 提交 `171b2828ff62a4937af7378e52852ba6f42be7a9` 的 artifact_manifest、原 QC、原 operations 和已归档的 task_manifest、manifest、metrics_by_seed 和 route_interventions。A 仅引用历史指标。B/C/D/E 各四频率和四个 Base_TimeE 逐项核对。历史 job 原样哈希，CPU2 仅从 output_root 拼接已验证的 relative。原 checkpoint 只读 SHA，不反序列化。历史实现指纹不与新实现比较。
- 按 audit.json 顺序一次读入一个 split/seed。逐片核对字节、SHA、shape、dtype、窗口、日期与官方 daytype。道路顺序由共享 node_mapping 的字符串 edge_id 和原 marker 双重限定。四量顺序取自共享目标规范。按相同日期、slot、节点规范化后核对 y、同频同采样 x、固定 bit 和原始结果。历史复算保留 float32 逐元素差及精确平局规则，汇总 float64，atol/rtol 均为 1e-5。新流入误差和间距用物理预测提升到 float64 后计算。所有道路和零流量均计入。
- 原候选缺失时该任务 blocked，记录预期路径，其他证据完整的任务继续。缺 Base 可保留中点分析和探针，缺 B/D 可保留其余比较。不会拿 selected prediction、训练面板、A 或其它 checkpoint 代替。部分报告保留在 O，QC 不通过时不自动归档到 G。候选缺失、对齐失败或缺少 P5 时不能给全量结论。
- 四阶段串接，最大分别为 4×8、16×7、8×15、1×12，每阶段可下调 workers 和 threads。基于 affinity、cgroup v2 祖先限额、CPU 上限和内存预算下调并发。记录启动负载，若有其它高负载任务可降低 `--cpu-limit`。各 worker 绑定不相交的 CPU 集合，设置 OMP、MKL、OpenBLAS、NumExpr、BLIS 上限，单 worker 内依次拟合各折。无嵌套 joblib 并发。
- 可用内存取 MemAvailable 与 cgroup 剩余额度的较小值。保留有效总内存的 20% 或 64 GiB 中较大者。并发预算取扣除保留后余额、可用量一半、384 GiB 和 CLI 上限的最小值。每进程用 RLIMIT_AS 限制虚拟地址空间，普通 16 GiB，探针 32 GiB。完整缓存按固定 9 日×5 采样和 20 个对象限制，一次完整尝试启动时要求临时盘空余超过 64 GiB、输出盘超过 8 GiB。T 仅存独立尝试的日块和 F3 缓存，不复制全套原数据。O 中保留未拆原件。resources.csv 给出墙钟秒、平均占用核数、峰值 RSS KiB、逻辑和物理读字节，报告进程为写清单前快照，最终值见收据。线程上限不代表实测占用。

## 预先限定的分析

**全量几何和规则。** final inflow 为主指标。记 e0、e1 为两候选绝对误差，delta=e1−e0，正数选 0。m 为中点，s 为非负半间距。Oracle 误差为 abs(abs(y−m)−s)。task 赢家取原四量 final MAE + 0.5 raw MAE 的精确最小者。两类 Oracle 精确平局用 fixed bit，near 包含差值不超过 1e−6×(1+最大绝对误差或损失) 的行。P1 对照的是精确任务赢家，原训练的近似平局处理另行描述。固定专家分别按校准多数、最低流入 MAE、最低任务损失确定，平局取 0。原路由置换沿用日期和 slot 的 SHA 派生 PCG64。平均和标定融合在物理值上四量共用权重，权重为专家 1 比例，步长 .05，按流入 MAE 选最小值，平局取较小权重。守恒残差为 end−start−inflow+outflow，WAPE 为百分数。

**偏移诊断。** 对 Base 和中点各取校准绝对残差中位数、校准平均半间距、当前冻结候选半间距作为 ±a。全部保留未截断预测。最后一项借用了专家间距。仅比较流入事后误差，不保证四状态守恒。固定到 Oracle 的改善分解为固定到中点及中点到 Oracle 两项。日期对比为描述性配对。

**类别和稳定性。** 描述表以四个校准日的去重四分位数固定边界，右端包含临界值。用于探针的分箱只用折内拟合日。observed/count 的 0 号为零，正值箱号加 1。speed 的 0 为无快照，1 为有快照但速度为零，其余加 2。order 按 p1−p0 的负、零、正编码 0/1/2。count_hour 用 count 箱×24+hour，observed_spacing 用 observed 箱×8+spacing 箱。每张条件表按 seed 单列，所以物理支持数与观测行数相等。道路小时 NPZ 使用 [road,hour]。条件最优 gain 相对该组实际路由。disagree 使用含平局的多数赢家，strict_disagree 比较 P(delta>0) 与 0.5 和 E(delta) 的方向，non_tie_disagree 排除精确平局投票。方向无差别时严格指标不记为相反。描述表可用当侧标签，不能用于部署。

原生与高低赢家分列。高低中的等预测独立计数，稳定性排除没有高低之分的行。日期、时隙、节点翻转按同一其余坐标的相邻位置计算，节点顺序不代表空间邻接。十个采样对加权一致性为 sum(min(gap_i,gap_j)×相同)/sum(min(gap_i,gap_j))，gap=abs(delta)，精确平局权重零。另列双方都非 near、双方都达到校准上四分位的结果。置换在各采样每个窗口独立打乱，保留类别边际。多数基准使用当日描述性边际。道路小时跨日比较要求拟合至少 10 个物理样本、当日至少 2 个，方向平局不计。C/E 只在完整 validation 决定一次 native swap，高低不换号。空支持或分母为零留空。

**拟合。** 4 个验证日轮流整日留出，随后 4 日重拟合，测试 5 日。每折拟合日期按 BLAKE2b-64 大端值排序，UTF-8 输入为 `42|YYYY_MM_DD|slot|edge_id`，按 slot 后节点序打破哈希平局。每日期取 floor(200000/拟合天数)，全部五采样成组。记录排序后日内行索引的小端 int64 SHA 和类别覆盖。统计规则和所有对照全量标定，所有评分全量。统计规则分别拟合 delta 与 ±1 投票，按道路和小时×daytype 分别向全局收缩 100，再按道路×小时×daytype 向两个父均值的平均收缩 50。支持为观测数/5。空组完全回退。

- F0 为道路类别、slot、周期及官方休息日。F1 加末步流入、速度和快照计数以及零标志。F2 加 final/raw 双候选四量、中心、有符号和绝对差及流入排序。F2logits 另加两个 logits 与差。F3 在 F2 上加入历史六输入末值、均值、首末差、非零率、平均绝对步差。只读 all_sp_c.npz 的 x_raw 和通道、窗口元数据，核对日期、节点、采样、末步三字段后按频率共享。可用 `--no-history` 禁用。缺失或不匹配记入 BLOCKERS，跳过该频率的 F3。无 hidden、真实渗透率或目标派生特征。不做条件连续融合。
- P1/P2/P3 使用同容量线性 CE，目标分别为任务赢家、流入赢家、按绝对 gap 除以拟合均值加权的流入赢家。P4 岭回归拟合 delta，P4HL 拟合 e_high−e_low，正选低。预测分值为零或高低相同回退校准固定专家。线性模型使用隐式道路 one-hot，拟合子集标准化其余输入，L2 系数 10，截距不惩罚。岭回归用 Schur 补。P5 为 sklearn HistGradientBoostingRegressor，32 轮、深度 4、12 叶、叶至少 500、禁用早停，道路用节点表位置的两个 64 进制分类字段。无 sklearn 则报告缺口，保留 NumPy 岭回归和统计规则。SciPy 不可用时 CE 用 60 步梯度下降。完整组合和依赖版本见 probe_plan.json，未列组合不拟合。
- LODO 按全量 final inflow MAE 等权平均，只在统计与学习探针中选，精确并列按 plan 的固定顺序。评分前先固化方案和日期，完成 LODO 后先写选择锁，再重拟合并评分 test。历史复现和全量描述会接触测试标签，不能用于选方案。原模型用验证日选过 checkpoint，原测试也已查看，仅作探索性诊断。每个采样共享同一模型种子与物理目标，不能把道路窗口当成独立试验。

## 交付和复现

input_manifest.json 记录身份与原件路径，fold_manifest.json 记录标定和拟合证据。probe_metrics.csv 为等权日期采样均值，seed_std 为五个种子各自跨日 MAE 的样本标准差。probe_by_date_seed.csv 为分日分采样表，probe_confusion.csv 按两种目标及三种平局口径给出支持。probe_regret_bins.csv 和 details 下的逐日逐采样 regret NPZ 保存分组后悔值，后者含道路顺序、分母、后悔值和及正确数。probe_paired、probe_recovery 的 summary 表先合并等大日期采样块的误差再算比例。兑现率=(固定−选择)/(固定−流入 Oracle)，超过 Base 的阈值=(固定−Base)/(固定−流入 Oracle)，只对硬选择且分母正时计算，不截断。Oracle 行仅作参照。

details 下的 linear_stat.npz 含各层 mu、scale、线性截距与稠密特征系数及末尾 1406 个道路系数、统计规则表和物理支持。树为 joblib 序列化，仅在可信来源且版本匹配时加载。详细数组为无 object 的 NPZ。最终报告引用的原始候选、训练权重、缓存均留在 CPU2。

合格归档在 G，先检查空间，单文件超过 89,999,999 字节即按该上限无损拆分。artifact_manifest.json 按原文件列 bytes 和 SHA256，parts 顺序即拼接顺序。按顺序二进制串接到 Git 以外的同名文件，复核原大小和 SHA256。归档前程序已逐片和流式重组核验。程序不执行 Git 提交。获得执行授权后另行核对产物、逐文件大小及待推送提交中的新增 blob，只将该批 G 的真实产物单独提交，不推送。
