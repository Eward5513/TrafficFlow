# CPU2 冻结 AFR 条件胜率与路由收益审计

批次 `timee_afr_conditional_tendency_cpu2`，协议 `afr_conditional_tendency_v1`。只允许另行授权后在 CPU2 正式执行。这里没有实测结果。代码独立于旧 AFR 实现扫描目录，读旧批次、写新批次。不需要先完成 expert_function，不运行旧 worker、神经网络前向、训练或 GPU 调度。

## 在 CPU2 准备会话

在交互式 Bash 执行。每次新开终端先设置这一段。本机默认代码根指向另一个 worktree，只在当前会话覆盖。保留本机数据、输出和临时根。

```bash
source "$HOME/.bashrc"
cd /mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-functional-routing
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset MSTT_AFR_DIRECT
PY=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
B=timee_afr_conditional_tendency_cpu2
O="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/$B"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/$B"
AUDIT=("$PY" -B -u -m analysis.mstt_afr_conditional_tendency_audit --jobs 8 --cpus 120)
hostname
git status --short --branch
df -h . "$TRAFFICFLOW_OUTPUT_ROOT" "$TRAFFICFLOW_TMP_ROOT"
```

确认 `exp/mstt-functional-routing`。首次全流程前台命令如下。默认运行到 report，交付核验通过的审查副本，不提交。

```bash
"${AUDIT[@]}"
```

也可以改为逐阶段运行。每行包含之前所有阶段，先等上一行结束。已有批次即使只跑过 prepare，也要加 `--resume`。

```bash
"${AUDIT[@]}" --until prepare
"${AUDIT[@]}" --resume --until lock
"${AUDIT[@]}" --resume --until score
"${AUDIT[@]}" --resume --until report
```

监控和复核可在另一终端执行。以 status.json 内的 session、阶段、PID、时间、worker 日志和 progress 为准，确认时间在推进。报告期间大表拷贝与生成图形可能较慢。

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

完整报告的原件在 `$O/reports/<generation>`。核查 status 指向的代次，不能按目录修改时间选。完整交付后可用本机解释器只读打印本次审查路径。

```bash
D=$("$PY" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["archive"])' "$O/status.json")
cat "$D/QC.json" "$D/BLOCKERS.md" "$D/REPORT.md"
head "$D/summary.csv"
git status --short --branch
```

只有取得独立的本地结果提交授权才执行下一行。重新核对所有依赖，仅提交当前完整代次，拒绝无关暂存项，核对索引 blob 和清单。不会 push。

```bash
"${AUDIT[@]}" --resume --until report --commit-results
```

## 来源、算力和恢复

- 主来源固定在提交 `4eabd95b5ad916b678e283bb86032b726e1ddc64`，批次 `timee_afr_v5_temporal_flatten_two_stage_gpu4`，代次 `c38abd46e6174bf9a72980c051350e3d`。通过 expert_function 的 inventory、daily、Panel 和原窗口读取器按角色重绑定 CPU2。核对原始请求、收据、50 条训练、24 份审计、8 份附录、原专家和 best_inflow_mae 权重与最早严格最小轮次。C_1h 采用 56 个 v2、9 个 v3 来源块。CPU2 原件由 cache_manifest 和 decision_manifest 定位。读入 physical.npz 和 decisions.npz 时复核实际字节与数组，旧文件内的 mean96 仅随 schema 核验后丢弃。严禁重提表征。
- C 为 FFN competition，E 为 head competition。各有 30min、1h、2h、day 的 variable_<frequency>_p5_p15，independent_fcd_v1。model_seed、schedule_seed 均为 42。按官方 split、sampling seed、日期、slot、节点表字符串 road_id 配对。每块 (slot−11)×1406+node_index，slot 11–287，输入 12 步、重建末步。训练 20 日仅采样 42，验证 4 日、测试 5 日各采样 42–46。每对象依次 7,789,240、7,789,240、9,736,550 行。一天五次观测共享物理键和真值。
- prepare 仅解码训练和验证行，测试侧仅检查文件身份、历史清单和收据。lock 在训练日估表和拟合探针，另在验证日整日留一和全验证重拟合统计表与校准器。每折移走整日五采样。全对象屏障核验八份锁、参数清单、来源、同频 C/E 的日期、窗口、真值、观测和索引摘要。缺锁不开放测试。score 在全局锁后读取测试，按原顺序分侧评分。无测试反馈。历史 fixed、blend 和模型权重用过验证，旧测试也曾被研究。
- 277 窗核对 classifier_metrics、metrics_by_day_seed 和 conditional 的同定义字段。按提交 `be4bd3331d1eef934acdbeab49515cd4529e7a94` 中 Stage2 代次 `bbe31f7750e1498fa79d55a9b532d0e3` 的 paired_by_seed，只对 slot 22–287 复算 fixed、router、blend、oracle_inflow，验证 7,479,920、测试 9,349,900 行，不重拟合。FP64 聚合 atol、rtol 均为 1e−8，计数精确。旧 FP32 任务损失保留旧校验器的 1e−5。偏差最大位置见 replay_qc，首个失败见日志。
- 控制器使用原 resources 函数。最多 8 个对象并行，单对象串行，互斥 affinity，每个至多 15 算子线程，合计至多 120，Torch inter-op 1。按 affinity、cgroup、可用内存与磁盘降并发。内存取 384 GiB、当前可用量一半、扣留 max(64 GiB, 有效总量 20%) 后余额的最小值，控制器预留 2 GiB，单 worker 40 GiB，进度点检查峰值，非内核隔离。scratch 派发门槛为 6 GiB 加每个并行对象 12 GiB。汇总按实际输出大小另留 20% 和 1 GiB，交付需原件总量的两倍另加 1 GiB。旧源核验、约 2.025 亿行、多组精确排序、96 次树拟合和压缩都是耗时项。门槛不代表实际峰值或耗时保证。
- O/operations 记录每次计划、事件与来源，O/barriers 封存全局锁。T 按阶段、对象、签名和代次保存请求、进度、worker.log、缓存与原子收据。签名绑定方案、源码、版本、根、来源和上游收据。恢复逐文件检查 SHA，失败代次保留，新代次重做该阶段及失效下游。保留 T 至交付及授权提交完成。完整原件交付失败时复用已验收报告。O 上的未拆分原件不删除。Git 交付复用 delivery，单片至多 89,999,999 字节。按 artifact_manifest.json 中每条记录的 parts 顺序在 Git 外二进制串接，先验各片 bytes、sha256，再验重组原件同两字段。无 parts 的文件直接核验。禁止加入 T、旧候选、训练数据或权重。无正式训练备份步骤。

## 估计与读表

所有误差均为物理流入车辆数，含零真值与负预测。a、b 是原专家 0、1 的投影后流入。先转 FP64，m=(a+b)/2，w=|b−a|，r=y−m，order=sign(b−a)。D_id=|a−y|−|b−y|，D_hi=|lo−y|−|hi−y|。正值选专家 1 或高侧。旧 delta 符号相反。以直接损失为准，检查 D_hi=order×D_id=clip(2r,−w,w)，g=|D_id|≤w，容差与不一致数量见 QC。strict 排除精确平局，non_near 只保留 g>1e−6×(1+两误差最大值)。所有预测先覆盖全行。当前平局、真值、真实 gap 与下界诊断不输入预测。观测逐行不超过真值时用观测作为诊断下界，否则只用零。production 用原四状态 FP32 final MAE 加 0.5 倍 raw MAE，近似平局用固定 bit，task_strict 排除精确任务平局。

表格主键前缀为 key、split，按内容再加 fit、direction、method、policy、baseline、metric、scope、date、seed 或分组列。道路按 UTF-8 字符串读取。direction=hi 是高侧，id 是原编号。fit=train 的预测在训练侧仅作描述，原分数的 train 标注指比较基准和分箱来源。fit=lodo 在验证为按留出日拼接，在测试为 refit。sensitivity50 为第二套查表。reference 是预设对照。日期空白结合 scope 解释，pooled 重算全侧指标，daily 为日期×采样，date 合并采样，seed 合并日期。CSV 空白与 NPZ 的 NaN 表示无支持、缺类、分母过小或不适用，不能填零。

1. **条件差异**。plan.json 的 layers 给出父表和追加列，widths 给出进制。G 为全局，R 为道路，T 为小时和官方日型，RH、RT、RO、RTO 分别增加小时、日型或观测。observed 编码 0、1、2 对应 0、1–2、≥3。RP、RPT、RPTO 使用粗时段，period 1、2、3 分别为 [07,09)、[17,19)、[22,06)，其他为 0。在 RPT 下分别看有效率、趋势、计数、速度和波动。ORDER 的 order 编码为符号加一，CAND 加中点和宽度。RTO_ORDER 加顺序，W 和 M 分别先加宽度和中点，FULL 都加。各折在拟合侧对非零连续量取去重右闭四分位，零单列 0，速度另有缺失 0、有效零 1。越界进入端箱。
2. **支持与收缩**。日期和物理键均去重。训练每行权重 1，验证每行 1/5，分子分母同步。根概率为 (wins+0.5)/(n+1)，D 为全行均值。其余为 (加权和+k×父值)/(n+k)。不足两日、支持不足或未见回退父层，主规格 (20,50)，敏感性 (50,200)。概率用有效胜负，D 用全行。参数文件为 parameters/对象/折/层.npz，键 key 按祖先到当前的字段从左至右乘进制后加码。idp0、hip0 是主概率，idd0、hid0 是主 D，后缀 1 为敏感性。分数条件附加末位 score。预测时不可用待评侧计数。
3. **探针**。CLOCK 含日历与平滑道路列，PRE 加 12 步合法观测，POST 加 a、b、排序、中点、宽度。道路列对两方向分别用除本日外的充分统计量向全局收缩 50，验证测试用全训练，绝不将道路编号当连续值。每日按 UTF-8 的 42|日期|slot|road_id 的 BLAKE2b-64 大端值稳定排序取 25,000，三组共享，先抽再筛严格标签。sample.npy 是按原顺序的全训练行号。分类 log_loss、回归 squared_error，各 40 轮，无早停或搜索，参数和类别掩码见 plan。数值树节点、类别位图、基值、输入列及道路统计见 parameters 下同名 NPZ，joblib 只留可信本机缓存。依赖或模型不全保留已有参数并阻断完整验收。
4. **旧分数**。M16、M64、F16、F64、F64-MAE、T-MAE、两条指定 T-CE 和原 router 共 58 组。score 已是 p1，按 sigmoid margin 与 logits.argmax 核对，正 margin 舍入 0.5 时沿用向 1 的 nextafter，精确并列选 0。高侧按 order 正用原值，负用 1−p1，零用 0.5 占位，硬路由按原编号后映射。map.G/R/RT 是编号常量同样翻转。cal. 为各折分数十分位去重右闭分箱，按有效物理支持每非空箱加 0.5 胜、1 总数后 PAVA 合并逆序邻箱。空箱延用左邻，左端取首个有效箱，常数回到根先验。R.、RT.、RT_ORDER. 是在同折父表加入分数箱。G. 的 cost 仅用验证分数箱估计 D。全部参数和折日期见 selection_lock、fold_manifest。
5. **行动**。vote 以概率超过 0.5 选择正侧，cost 以 D 超过 0 选择正侧，并列回退 v5 fixed。高侧动作必须看当前次序，均标 POST，候选相等回退 fixed。原始路由只计一次原生行动。ROAD-COST 用训练道路未收缩平均 D，等号取 0。blend 用验证锁定的专家 1 权重做连续融合。所有硬选择核对误差等于 Oracle 加 g×错选指示量。delta 为相对基准每行净收益，正值有利。

## 从证据复核报告

- REPORT.md 的八对象表由 summary.csv 生成。QC.json、BLOCKERS.md、source_manifest.json、resources.csv、replay_qc.csv 保留来源、阶段、采样与资源证据。图源在 figures/，figures.json 绑定图表摘要。T-MAE 为事前统一展示例，其余方法同等交付。
- legacy_summary.csv 按 58 组×两侧×两方向列对照。raw、calibrated 各对同拟合来源的 RT，score_R、score_RT、score_order 是加分数箱对相应父表的 ΔBS。keep_rate 和 fixed_gain 按原编号硬选择计算，cal_vote 和 bin_cost 是相对 fixed 的校准投票与分数箱 D 收益。summary 的 static_fraction 是 R 相对 G 的 ΔBS 除以 RTO 相对 G 的正 ΔBS，不截断。non_near.csv 保留去近似平局的主方法概率指标，sensitivity 的 current、reference 为同一子集上的损失。
- geometry.csv 按 group 列出误差和、偏差、区间、胜率、r 与 gap 分位。detail/对象/侧/order_*.npz 用节点、小时或时段的自然索引，严格翻转的分母 comparable 只含同日同采样相邻且两端非零的对，按后一时隙归组。
- detail/对象/侧/condition_cells/*.npz 和 parameters 均无 pickle。group_* 是解码列，road 是 source_manifest 的 nodes 下标。rows、strict 为原始行数，physical、physical_strict 为去重物理数，support、effective 为加权数。各方向 wins、sum、positive、negative 是原始胜数、D 和、正幅和、负幅绝对和，rate 分母 strict，D 分母 rows。order 与赢家的四格应加总到 strict。列及文件顺序由层名、升序 key 和文件 SHA 固定。
- conditional_replication 按训练收缩概率阈值、直方图与相对父表偏移组复核新侧胜率，cell_quantiles 另列道路等权，deviation_spread 看首尾差。cross_split 按训练支持比较验证和测试各自相对同一训练父预测的残差，仅作跨侧描述。fallback 的 unseen、low、used 合计 n。matched_road_hour_contrasts 只选训练有效量和日数合格的最低与最高观测档，expected 是训练拟合高档减低档，gap 为平均 g。matched_summary 按等权或较小训练支持加权，双档有胜负且训练方向非零才进复现分母。
- probability_metrics 为全侧，metrics_by_date_seed 为其余范围。n00…n11 真类在前。tied 是落在重复分值的行比例。AUC 并列半分，单类 BA 和 AUC 留空。bs_sum 和 ll_sum 分别除 n 得 Brier 与自然对数损失，仅对数裁至 [1e−12,1−1e−12]。probability_gain 的 numerator 是相同掩码下基准损失和减当前，skill 除以 base_sum。reliability_bins 的 width、fit、route0/1 分别为等宽箱、拟合等频箱和原硬选择内部，bias 为预测减胜率，bin_summary 给 ECE 和票数与代价相反的覆盖。
- within_road 按道路等权与正负对加权，detail 下 rank_*.npz 按原节点顺序。pair 在相同 seed、路、slot、日型下只比较不同日期且严格赢家不同的行。alignment_controls 按同日型排序穷举非零日期循环移位，五采样一起动，小时内移 6 格，首小时单点跳过。只动分数，错位 BS 减真实 BS 为 bs_loss，真实减错位为 rank_loss、gain_loss。不可据此做独立试验显著性推断。
- decision_cost 覆盖全行，keep、correct、wrong、tie 合计 n，benefit−harm=net=default_error−error，net/n=delta，conditional 仅除以 switches，recovery 用默认至 Oracle 的空间。regression 单报 D，cost_groups 的 gap 0 为平局，其余用训练非零 g 的 q75、q90、q99 右闭分箱。不同分区不可累加。sensitivity 重评冻结主规则的非近平、边界、零值和 266 窗等子集。
- sampling_summary 为采样或日期等权与样本标准差。paired_effects 按 metric、baseline 给每日分母 n 和 numerator，日期空白行给 pooled、日期等权、同号日数、逐日剔除均值范围与最大日贡献。按日期同步枚举 4⁴ 或 5⁵ 次有放回组合，每次先加总再相除，macro.csv 再在对象间等权，low/high 为 2.5% 和 97.5% 分位。仅作小样本敏感性。全部判断限于当前特征、候选、历史日期与采样范围。
