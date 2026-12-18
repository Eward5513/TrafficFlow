# CPU2 冻结 AFR 条件胜率与路由收益审计

批次 `timee_afr_conditional_tendency_cpu2`，协议 `afr_conditional_tendency_v2`。只允许另行授权后在 CPU2 正式执行。这里没有实测结果。代码独立于旧 AFR 实现扫描目录，读旧批次、写新批次。不需要先完成 expert_function，不运行旧 worker、神经网络前向、训练或 GPU 调度。

## 在 CPU2 准备会话

在 CPU2 已有的 `exp/mstt-functional-routing` 工作树内打开交互 Bash，沿用该机 `.bashrc` 激活的 trafficflow 环境。只在当前会话覆盖代码根。保留该机数据、输出和临时根。下列命令仅供另行授权后使用。

```bash
source "$HOME/.bashrc"
cd "$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset MSTT_AFR_DIRECT
PY="${CONDA_PREFIX:?需要 CPU2 的 trafficflow 环境}/bin/python"
B=timee_afr_conditional_tendency_cpu2
O="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/$B"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/$B"
AUDIT=("$PY" -B -u -m analysis.mstt_afr_conditional_tendency_audit)
hostname
git status --short --branch
df -h . "$TRAFFICFLOW_OUTPUT_ROOT" "$TRAFFICFLOW_TMP_ROOT"
```

确认 `exp/mstt-functional-routing`。首次全流程前台命令如下。默认运行到 report，交付核验通过的审查副本，不提交。

```bash
"${AUDIT[@]}"
```

手动限流示例为 `"${AUDIT[@]}" --resume --jobs 8 --cpus 48`，首次限流去掉 `--resume`。省略 jobs 用下表上限，显式 1–24 限制所有计算阶段，8 会把 score 限至 8，单 worker 仍至多 5 线程。

也可以改为逐阶段运行。每行包含之前所有阶段，先等上一行结束。已有批次即使只跑过 prepare，也要加 `--resume`。

```bash
"${AUDIT[@]}" --until prepare
"${AUDIT[@]}" --resume --until lock
"${AUDIT[@]}" --resume --until score
"${AUDIT[@]}" --resume --until report
```

prepare 只读训练和验证行。lock 完成包含八份锁的 gate。score 截止包含三侧分片及 cross，完成时应有 48 份计算收据。report 含 QC、原件封存和交付。监控和复核可在另一终端执行。以 status.json 内的 session、阶段、PID、时间、worker 日志和 progress 为准，确认时间在推进。报告期间大表拷贝与生成图形可能较慢。

```bash
cat "$O/status.json"
find "$O/operations" -name events.jsonl -printf '%T@ %p\n' | sort -nr | head
find "$T" -name progress.json -printf '%T@ %p\n' | sort -nr | head
find "$T" -name worker.log -printf '%T@ %p\n' | sort -nr | head
find "$O/reports" "$G" -name QC.json -print
```

`touch "$O/STOP"` 停止新派发，等当前对象阶段结束后退出 3。强制中断后 worker 仍可能运行并持有同一 flock。先等所有进程退出，不删锁或损坏现场。异常中断、交付失败或停止后恢复如下。

```bash
if [ -f "$O/STOP" ]; then mv "$O/STOP" "$O/STOP.$(date -u +%s)"; fi
"${AUDIT[@]}" --resume
```

退出 0 表示请求的阶段完成，提前截止不代表报告通过。缺来源、矩阵、依赖、配对、审计、交付或提交失败会非零退出。状态 partial 及错误保留在 O，启动参数、主机、分支或锁错误可能在生成状态前退出。单个评分失败不撤销其他对象的收据。若原件缺失，按 operations 下对象的 expected_files、blocked 和 v5 原始清单恢复相同路径、字节和 SHA-256 后重试。程序不会修复旧来源、用汇总数据替代行或安装依赖。

每次恢复先复核来源和内容。单侧失效只重算该侧、依赖它的 cross 和报告。prepare 或 lock 收据改变会使全局屏障和依赖它的分片失效。v1 单体收据及其表不可复用。限流参数只记执行信息，不改变拟合签名。STOP 排空、失败或部分交付后保留本批次全部目录。交付失败保留已验收原件和 delivery_failed.json，恢复时重新验 SHA 后只续交付。历史来源只读。

完整报告的原件在 `$O/reports/<generation>`。核查 status 指向的代次，不能按目录修改时间选。完整交付后可用本机解释器只读打印本次审查路径。

```bash
D=$("$PY" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["archive"])' "$O/status.json")
cat "$D/QC.json" "$D/BLOCKERS.md" "$D/REPORT.md"
head "$D/summary.csv"
"$PY" -B -c 'import json,sys
q=json.load(open(sys.argv[1]))
r=json.load(open(sys.argv[2]))["receipts"]
assert q["passed"] and len(r)==48 and sorted(r)==q["expected"]==q["completed"]
print(sorted(r))' "$D/QC.json" "$D/source_manifest.json"
git status --short --branch
```

只有取得独立的本地结果提交授权才执行下一行。重新核对所有依赖，仅提交当前完整代次，拒绝无关暂存项，核对索引 blob 和清单。不会 push。

```bash
"${AUDIT[@]}" --resume --until report --commit-results
```

## 来源、算力和恢复

- 主来源固定在提交 `4eabd95b5ad916b678e283bb86032b726e1ddc64`，批次 `timee_afr_v5_temporal_flatten_two_stage_gpu4`，代次 `c38abd46e6174bf9a72980c051350e3d`。通过 expert_function 的 inventory、daily、Panel 和原窗口读取器按角色重绑定 CPU2。核对原始请求、收据、50 条训练、24 份审计、8 份附录、原专家和 best_inflow_mae 权重与最早严格最小轮次。C_1h 采用 56 个 v2、9 个 v3 来源块。CPU2 原件由 cache_manifest 和 decision_manifest 定位。读入 physical.npz 和 decisions.npz 时复核实际字节与数组，旧文件内的 mean96 仅随 schema 核验后丢弃。严禁重提表征。
- C 为 FFN competition，E 为 head competition。各有 30min、1h、2h、day 的 variable_<frequency>_p5_p15，independent_fcd_v1。model_seed、schedule_seed 均为 42。按官方 split、sampling seed、日期、slot、节点表字符串 road_id 配对。每块 (slot−11)×1406+node_index，slot 11–287，输入 12 步、重建末步。训练 20 日仅采样 42，验证 4 日、测试 5 日各采样 42–46。每对象依次 7,789,240、7,789,240、9,736,550 行。一天五次观测共享物理键和真值。
- prepare 仅解码训练和验证行，测试侧仅检查文件身份、历史清单和收据。lock 在训练日估表和拟合探针，另在验证日整日留一和全验证重拟合统计表与校准器。每折移走整日五采样。全对象屏障核验八份锁、参数清单、来源、同频 C/E 的日期、窗口、真值、观测和索引摘要。缺锁不开放测试。score 在全局锁后才读取测试，一份任务只构造一侧 Panel，所有方向和方法串行共用。无测试反馈。历史 fixed、blend 和模型权重用过验证，旧测试也曾被研究。
- 277 窗核对 classifier_metrics、metrics_by_day_seed 和 conditional 的同定义字段。按提交 `be4bd3331d1eef934acdbeab49515cd4529e7a94` 中 Stage2 代次 `bbe31f7750e1498fa79d55a9b532d0e3` 的 paired_by_seed，只对 slot 22–287 复算 fixed、router、blend、oracle_inflow，验证 7,479,920、测试 9,349,900 行，不重拟合。FP64 聚合 atol、rtol 均为 1e−8，计数精确。旧 FP32 任务损失保留旧校验器的 1e−5。偏差最大位置见 replay_qc，首个失败见日志。

### CPU2 分阶段上限

|阶段|任务数|进程 × 每进程算子线程上限|每进程内存准入|每任务新增 scratch 预留|
|---|---|---|---|---|
|inventory、gate|各 1|1 × 1|控制器 8 GiB 内|控制文件|
|prepare|8|8 × 4|16 GiB|8 GiB|
|lock|8|8 × 15|40 GiB|4 GiB|
|score|24|24 × 5|40 GiB|6 GiB|
|cross|8|8 × 4|16 GiB|2 GiB|
|report、QC、交付|1|1 × 4，沿用单线程控制器|合计 32 GiB|按实际大小|

- 各阶段不重叠。prepare 每对象串行读取日块。lock 每对象串行拟合 12 个 HGB，共 96 个。score 以 test、validation、train 按对象轮转派发。cross 等待同对象三份收据，核验来源、参数与屏障，仅从条件格与清单复算。按对象和 train、validation、test、cross 顺序流式并表。计算收据键为 prepare/对象、lock/对象、score/对象/侧、cross/对象。跨侧明细在 detail/对象/within_parent，三侧明细仍在 detail/对象/侧。核对 QC 的 expected、completed、checks.sides 与 checks.cross，逐对象 65 块，合计 520 块、202,520,240 基础行。任一必需分片缺失或会计不闭合均不能通过。
- affinity 和 cgroup 配额取小，至少为控制器留一核，算子总量还受 120 和 --cpus（默认 120）约束。worker CPU 集互斥，禁止嵌套并行，BLAS、NumExpr、Torch inter-op 各 1。默认控制器 1 线程。进程数取阶段、用户、待办、CPU、内存、磁盘准入最小值，CPU 紧张可再降线程。
- 读取共享 resources 的底层可用字节、总量与 CPU 数，本审计独立计算。MemAvailable 与各级 cgroup 剩余额取小，保留 max(128 GiB, 有效总量 15%) 和控制器 8 GiB。阶段初始 worker 合计上限为余额与 960 GiB 的较小者。每次派发再从实时余额扣活动任务尚未使用的预留与新任务预留，RSS 不可读按零占用。余量减少时等待，空闲仍不足则 blocked。进度点检查峰值，超限留现场。无内核硬隔离，上限不表示实际峰值、耗时或满载保证。
- 已保留的缓存与明细体现在当前剩余空间。scratch 另留 6 GiB 和表中各在途任务预算，输出、归档各留 1 GiB，按设备合并。报告再留非 prepare 文件总量的 1.2 倍，交付另留原件的两倍。查 operations 会话的 plan、阶段 JSON、events.jsonl、status 与 worker 进度，核对实际进程峰值、线程分配、RSS、CPU 秒、墙钟、读写字节、限流和失败原因。execution.json 记录报告前阶段，resources.csv 包含各收据的原执行配置。报告与交付耗用看最终 status。
- O/operations 记录每次计划、事件与来源，O/barriers 封存全局锁。T 按阶段、对象、评分侧（仅 score）、签名和代次保存请求、进度、worker.log、缓存与原子收据。签名绑定方案、源码、版本、根、来源和上游收据。恢复逐文件检查 SHA，失败代次保留，新代次重做该阶段及失效下游。保留 T 至交付及授权提交完成。完整原件交付失败时复用已验收报告。O 上的未拆分原件不删除。Git 交付复用 delivery，单片至多 89,999,999 字节。按 artifact_manifest.json 中每条记录的 parts 顺序在 Git 外二进制串接，先验各片 bytes、sha256，再验重组原件同两字段。无 parts 的文件直接核验。禁止加入 T、旧候选、训练数据或权重。本批次无正式训练。日后若另行授权训练，完整原始发布目录按相同相对路径归档至 CPU2，已在 CPU2 则核验原位归档。

## 估计与读表

所有误差均为物理流入车辆数，含零真值与负预测。a、b 是原专家 0、1 的投影后流入。先转 FP64，m=(a+b)/2，w=|b−a|，r=y−m，order=sign(b−a)。D_id=|a−y|−|b−y|，D_hi=|lo−y|−|hi−y|。正值选专家 1 或高侧。旧 delta 符号相反。以直接损失为准，检查 D_hi=order×D_id=clip(2r,−w,w)，g=|D_id|≤w，容差与不一致数量见 QC。strict 排除精确平局，non_near 只保留 g>1e−6×(1+两误差最大值)。所有预测先覆盖全行。当前平局、真值、真实 gap 与下界诊断不输入预测。观测逐行不超过真值时用观测作为诊断下界，否则只用零。production 用原四状态 FP32 final MAE 加 0.5 倍 raw MAE，近似平局用固定 bit，task_strict 排除精确任务平局。

表格主键前缀为 key、split，按内容再加 fit、direction、method、policy、baseline、metric、scope、date、seed 或分组列。道路按 UTF-8 字符串读取。direction=hi 是高侧，id 是原编号。fit=train 的预测在训练侧仅作描述，原分数的 train 标注指比较基准和分箱来源。fit=lodo 在验证为按留出日拼接，在测试为 refit。sensitivity50 为第二套查表。reference 是预设对照。日期空白结合 scope 解释，pooled 合并全侧损失，排序受折限制，daily 为日期×采样，date 合并采样，seed 合并日期。CSV 空白与 NPZ 的 NaN 表示无支持、缺类、分母过小或不适用，不能填零。

1. **条件差异**。plan.json 的 layers 给出父表和追加列，widths 给出进制。G 为全局，R 为道路，T 为小时和官方日型，RH、RT、RO、RTO 分别增加小时、日型或观测。observed 编码 0、1、2 对应 0、1–2、≥3。RP、RPT、RPTO 使用粗时段，period 1、2、3 分别为 [07,09)、[17,19)、[22,06)，其他为 0。在 RPT 下分别看有效率、趋势、计数、速度和波动。ORDER 的 order 编码为符号加一，CAND 加中点和宽度。RTO_ORDER 加顺序，W 和 M 分别先加宽度和中点，FULL 都加。各折在拟合侧对非零连续量取去重右闭四分位，零单列 0，速度另有缺失 0、有效零 1。越界进入端箱。
2. **支持与收缩**。日期和物理键均去重。训练每行权重 1，验证每行 1/5，分子分母同步。根概率为 (wins+0.5)/(n+1)，D 为全行均值。其余为 (加权和+k×父值)/(n+k)。不足两日、支持不足或未见回退父层，主规格 (20,50)，敏感性 (50,200)。概率用有效胜负，D 用全行。参数文件为 parameters/对象/折/层.npz，键 key 按祖先到当前的字段从左至右乘进制后加码。idp0、hip0 是主概率，idd0、hid0 是主 D，后缀 1 为敏感性。分数条件附加末位 score。预测时不可用待评侧计数。
3. **探针**。CLOCK 含日历与平滑道路列，PRE 加 12 步合法观测，POST 加 a、b、排序、中点、宽度。道路列对两方向分别用除本日外的充分统计量向全局收缩 50，验证测试用全训练，绝不将道路编号当连续值。每日按 UTF-8 的 42|日期|slot|road_id 的 BLAKE2b-64 大端值稳定排序取 25,000，三组共享，先抽再筛严格标签。sample.npy 是按原顺序的全训练行号。分类 log_loss、回归 squared_error，各 40 轮，无早停或搜索，参数和类别掩码见 plan。数值树节点、类别位图、基值、输入列及道路统计见 parameters 下同名 NPZ，joblib 只留可信本机缓存。依赖或模型不全保留已有参数并阻断完整验收。
4. **旧分数**。M16、M64、F16、F64、F64-MAE、T-MAE、两条指定 T-CE 和原 router 共 58 组。score 已是 p1，按 sigmoid margin 与 logits.argmax 核对，正 margin 舍入 0.5 时沿用向 1 的 nextafter，精确并列选 0。高侧按 order 正用原值，负用 1−p1，零用 0.5 占位，硬路由按原编号后映射。map.G/R/RT 是编号常量同样翻转。cal. 为各折分数十分位去重右闭分箱，按有效物理支持每非空箱加 0.5 胜、1 总数后 PAVA 合并逆序邻箱。空箱延用左邻，左端取首个有效箱，常数回到根先验。R.、RT.、RT_ORDER. 是在同折父表加入分数箱。G. 的 cost 仅用验证分数箱估计 D。全部参数和折日期见 selection_lock、fold_manifest。
5. **行动**。vote 以概率超过 0.5 选择正侧，cost 以 D 超过 0 选择正侧，并列回退 v5 fixed。高侧动作必须看当前次序，均标 POST，候选相等回退 fixed。原始路由只计一次原生行动。ROAD-COST 用训练道路未收缩平均 D，等号取 0。blend 用验证锁定的专家 1 权重做连续融合。所有硬选择核对误差等于 Oracle 加 g×错选指示量。delta 为相对基准每行净收益，正值有利。

## 从证据复核报告

- HGB 参数 NPZ 中，`columns` 按原始输入顺序记录特征名，`transformed_columns` 按拟合后预处理器的输出顺序记录特征名。解读树节点的 `feature_idx` 时用后者。导出时核对每组输入输出列数相等，且所有输入列恰好出现一次。
- REPORT.md 的八对象表由 summary.csv 生成。QC.json、BLOCKERS.md、source_manifest.json、resources.csv、replay_qc.csv 保留来源、阶段、采样与资源证据。图源在 figures/，figures.json 绑定图表摘要。T-MAE 为事前统一展示例，其余方法同等交付。
- legacy_summary.csv 按 58 组×两侧×两方向列对照。raw、calibrated 各对同拟合来源的 RT，score_R、score_RT、score_order 是加分数箱对相应父表的 ΔBS。keep_rate 和 fixed_gain 按原编号硬选择计算，cal_vote 和 bin_cost 是相对 fixed 的校准投票与分数箱 D 收益。summary 的 static_fraction 是 R 相对 G 的 ΔBS 除以 RTO 相对 G 的正 ΔBS，不截断。non_near.csv 保留去近似平局的主方法概率指标，sensitivity 的 current、reference 为同一子集上的损失。
- geometry.csv 按 group 列出误差和、偏差、区间、胜率、r 与 gap 分位。detail/对象/侧/order_*.npz 用节点、小时或时段的自然索引，严格翻转的分母 comparable 只含同日同采样相邻且两端非零的对，按后一时隙归组。
- detail/对象/侧/condition_cells/*.npz 和 parameters 均无 pickle。group_* 是解码列，road 是 source_manifest 的 nodes 下标。rows、strict 为原始行数，physical、physical_strict 为去重物理数，support、effective 为加权数。各方向 wins、sum、positive、negative 是原始胜数、D 和、正幅和、负幅绝对和，rate 分母 strict，D 分母 rows。order 与赢家的四格应加总到 strict。列及文件顺序由层名、升序 key 和文件 SHA 固定。
- conditional_replication 和 deviation_spread 描述相对训练父预测的偏移。cross_split 的 relative_to_train_parent 只作参照，legacy_equal_sign 保留旧符号相等比例。回答父内差异用 within_parent。按训练分箱和完整父键，先排有效支持小于 20，再排有效日不足 2，再依次排验证、测试无严格胜负的子格和只余单格的父层。low_train、few_days、missing_validation、missing_test、singleton_child 互斥。每侧按同一组训练有效支持加权，独立计算父均值及子格偏移，验算各父加权偏移均值绝对值 ≤1e−12。detail/对象/within_parent/层.npz 以训练 key 对齐，含 parent、weight、各侧严格行和格内去重物理键、各方向经验胜率、父均值和偏移。原始支持见三侧 condition_cells。跨格物理计数和可能重复，覆盖率按严格行。相关用所有共同格。绝对值 ≤1e−12 视为无方向，双方零、仅一侧零单列数量和权重，agreement 仅以双方可定向权重为分母。no_common_parent、zero_variance、no_direction 分别表示无合格父层、零方差、无可定向支持。以上均为事后描述。
- matched_road_hour_contrasts 锁定训练合格最高最低观测档和收缩后方向，含各侧 D、平均 g 及高减低差额。matched_summary 按等权或较小训练支持加权，scope=side 看各自双档覆盖，common 看两侧共同覆盖。缺档不进配对，训练无方向不进命中分母，新侧零差仍进分母但不算命中。训练无合格对保留空表头和 no_train_contrast。示例只按训练支持排序。
- fallback 保留折级 unseen、low、used。activation 按日期、日型、折和总体分别报告 p 与 d。unseen、support_only、days_only、both、used 互斥，low_support 和 few_days 可重叠。eligible 是满足拟合门槛，当前规则全部直接启用。fallback_sources 给出递归后最终来源。changed 为相对 baseline 预测变化超过 1e−12，switched 为最终编号变化。n、usage、changed_rate、switch_rate 按全行，valid 系列对 p 用严格行，对 d 用全行。FULL 同列直接父 M 和指定 RTO_ORDER。activation_gain 的 BS、LL 仅严格行，vote 与 cost 的 MAE 全行。used_delta 在拟合表直接启用的同一批行比较，no_activation 或 no_strict_active 留空，全面板分子核对启用加回退。未见日型和日数不足时该条件下无法判断。
- probability_metrics 为全侧，metrics_by_date_seed 为其余范围。n00…n11 真类在前。tied 是落在重复分值的行比例。AUC 并列半分，单类 BA 和 AUC 留空。bs_sum 和 ll_sum 分别除 n 得 Brier 与自然对数损失，仅对数裁至 [1e−12,1−1e−12]。probability_gain 的 numerator 是相同掩码下基准损失和减当前，skill 除以 base_sum。reliability_bins 的 width、fit、route0/1 分别为等宽箱、拟合等频箱和原硬选择内部，bias 为预测减胜率，bin_summary 给 ECE 和票数与代价相反的覆盖。
- score_source 区分 historical_frozen、train_fit、validation_lodo 和 validation_refit。fold_keys 连接 fold_manifest 获取本轮拟合与评分日期，历史权重选择另记。训练侧 in_sample 只作描述。验证 LODO 在同一留出日内比较，五采样一起留出。probability_metrics、metrics_by_date_seed、non_near、sampling_summary、小时错位和 within_road 统一先分折再加 concordance 与 pairs，分母是各折胜数乘负数之和。路内先按路合并各折，再报道路等权和对数加权。rank NPZ 的 by_fold 末轴为 concordance、pairs、tied_rows、n、wins、tied_pairs。方差含折间变化。跨折 pair、cross_date、日期轮移均为 NA，原因为 cross_fold_not_comparable。无折内正负对时 AUC 留空。可加损失仍按总和除计数。
- 冻结分数（含测试 refit）在相同 seed、路、slot、日型的异胜行间计算日期排序。alignment_controls 只移动分数，五采样一起穷举同型日非零循环轮移，单例 singleton 单列。group=all 先在日型内平均各轮移，BS 按严格目标数、AUC 按可算日型严格目标数、投票收益按全行加权。小时内移 6 格，首小时单点跳过。bs_loss 为错位减真实，rank_loss、gain_loss 为真实减错位。收益统一为以目标行次序和 fixed 解平局的 vote，相对固定参照投票，不解释为 D 收益。原生硬路由另报。
- calibration_gain 按逐日及总体严格行给出 58 组两方向的 BS、LL 直接增益 raw−cal。raw_vs_rt 与 cal_vs_rt 共用当折 RT，后者减前者等于直接增益。legacy_summary 的 raw 用训练 RT，calibrated 用新拟合 RT，不能直接相减。regression.correct 按最终编号核对严格赢家，estimate_zero 单列估计零值。报告分开复核共同条件差异、可预测倾向、旧分数增量和实际 MAE。仅在验证和测试同向、有支持且对照相符时提示继续独立日期核验。去一日与最大日占比见 paired_effects。小时错位仅作补充。
- decision_cost 覆盖全行，keep、correct、wrong、tie 合计 n，benefit−harm=net=default_error−error，net/n=delta，conditional 仅除以 switches，recovery 用默认至 Oracle 的空间。regression 单报 D，cost_groups 的 gap 0 为平局，其余用训练非零 g 的 q75、q90、q99 右闭分箱。不同分区不可累加。sensitivity 重评冻结主规则的非近平、边界、零值和 266 窗等子集。
- sampling_summary 为采样或日期等权与样本标准差。paired_effects 按 metric、baseline 给每日分母 n 和 numerator，日期空白行给 pooled、日期等权、同号日数、逐日剔除均值范围与最大日贡献。按日期同步枚举 4⁴ 或 5⁵ 次有放回组合，每次先加总再相除，macro.csv 再在对象间等权，low/high 为 2.5% 和 97.5% 分位。仅作小样本敏感性。全部判断限于当前特征、候选、历史日期与采样范围。
