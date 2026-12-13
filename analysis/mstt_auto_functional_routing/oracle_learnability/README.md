# CPU2 冻结 AFR 候选审计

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
