# CPU2 冻结 AFR 专家功能、选择性切换与错误定位

本目录定义单批次 `timee_afr_expert_function_routing_error_cpu2`。以下命令只供另行授权正式审计后执行。入口不会调用神经网络前向、重训分类器、生成数据、申请 GPU 或修改 v5。授权实施本身不产生实测结论。

## 启动、恢复与交付

进入 CPU2 的 `exp/mstt-functional-routing` 工作树，在交互 Bash 中沿用本机 trafficflow 环境。该机默认代码根可能指向另一工作树，下面只覆盖当前会话。需要 NumPy、pandas、matplotlib、psutil 和已有 MSTT 数据读取所需的 Torch 等依赖。

```bash
source "$HOME/.bashrc"
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
cd "$TRAFFICFLOW_CODE_ROOT"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
AFR=("$CONDA_PREFIX/bin/python" -B -u -m analysis.mstt_auto_functional_routing.oracle_learnability.expert_function)
B=timee_afr_expert_function_routing_error_cpu2
O="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/$B"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/$B"
git status --short --branch
df -h . "$TRAFFICFLOW_OUTPUT_ROOT" "$TRAFFICFLOW_TMP_ROOT"
```

获准完成正式审计和本地结果提交后，首次运行以下前台命令。仅授权生成、未授权提交时去掉 `--commit-results`。

```bash
"${AFR[@]}" --commit-results
```

控制器和已有 worker 都已结束后，恢复同一批次。若上次仅交付或提交失败，也用此命令。

```bash
"${AFR[@]}" --resume --commit-results
```

可用 `--until prepare`、`--until lock`、`--until score` 截止到对应阶段。默认 `--until report` 串起全部阶段。再次进入已有批次须带 `--resume`，先按签名及收据 SHA 检查已完成对象，保留失败目录，缺失或损坏的阶段使用新代次。恢复粒度为对象×阶段。某个对象未锁定时八对象都不读测试标签。锁定后某个对象评分失败时继续其余对象。默认流程有缺口写 partial 包，退出 2，不自动提交。0 表示所请求流程完成，环境、锁或交付失败另行非零退出。单阶段成功不能代替最终 QC。

```bash
cat "$O/status.json"
find "$T" -name progress.json -printf '%T@ %p\n' | sort -nr | head
```

控制器独占 flock，worker 继承锁。每次会话在 O/operations 下写状态与 events.jsonl。T 下按阶段、对象、签名和代次保存请求、worker.log、进度、收据和紧凑列。记录进程、实际线程、RSS、CPU、I/O、可用量与错误。每阶段最多 8 个对象进程，默认每项至多 15 算子线程，affinity 不重叠。按 cgroup、可见 CPU 与内存下调，`--jobs`、`--cpus` 可进一步限制。限制 BLAS、OMP、NumExpr、Torch，interop 为 1。每 worker 按 40 GiB 准入和峰值验收，无内核硬隔离。共用旧控制器的内存计算，最多 384 GiB、可用一半且保留 max(64 GiB, 有效总量 20%)。资源不足时保留现场。初次 T 预留 96 GiB，恢复 40 GiB，O 预留 20 GiB。图表和汇总由单进程完成。

原件在 O/reports/代次，正式交付到 G/代次。按 artifact_manifest.json 中 parts 的顺序在 Git 外二进制串接，核对原件 bytes 和 SHA-256。复用 delivery 的逐片、流式重组及 checkout 容量校验，每片最多 89,999,999 字节。仅完整包可通过上述显式开关在当前分支单独提交，拒绝无关暂存项并核对索引 blob。入口不 push。CPU2 保留未拆分原件。不要把 T 或旧预测、训练数据放入 Git。

## 身份与时间顺序

1. 固定提交 `4eabd95b5ad916b678e283bb86032b726e1ddc64` 中 v5 的 `c38abd46e6174bf9a72980c051350e3d`。校验 Git manifest、各文件 SHA、complete QC 和 50/24/8 计数。每对象核对原请求签名、收据、选轮、权重 SHA、物理版本、四状态与 AllSpC 标准化、图和官方日历。历史 JSON 保留原路径参与摘要，只在读取时通过 data_root 绑定本机。C_1h 沿用 v5 配对的 56 个 v2 与 9 个 v3 来源，不读取旧预测替换候选。
2. prepare 只读取训练和验证的实际行。测试只检查既有来源元数据、索引和收据。按 manifest 的 split、日期、sampling seed、目标 slot 和字符串 road_id 配对。每天从 slot 11 开始，行号为 (slot−11)×1406+节点序号。顺序、目标、固定 bit、原序列和末步三字段与 v5 对齐。训练 20 日 seed 42，验证 4 日和测试 5 日均为 42–46，分别 7,789,240、7,789,240、9,736,550 行。按日复用原始读取和物理校验，一次保留所有路由的分数，丢弃 mean96，不需要 Flatten。
3. lock 每对象只从训练统计和验证选择构建参数、分箱、曲线和排名。全体选择锁验收后核对同频 C/E 的键、目标、观测和窗口摘要，写入 O/barriers。score 先核对锁再按 split 共享同一面板，逐侧计算几何、条件、旧决策和新策略。没有基于测试结果回选的入口。
4. report 从已通过的评分收据汇表、生成中文报告和图表。source_manifest 记录实施签名、来源和收据，selection_lock 绑定 parameters 下的数组。旧逐行字段沿 source_manifest 对应的 v5 dataset、cache 和 decision manifest 读取。按相同源与代码在空批次执行即可重建，不需要隐藏层或额外推理。selected_regions 按道路、时间及观测条件列出验证锁定的道路默认切换方案的覆盖与贡献。

## 预先规定的统计与规则

- final、raw 已是物理量。流入用 FP64 绝对误差。task 用原 FP32 四状态 final MAE 加 0.5×raw MAE，按行升为双精度汇总，同时重算物理 objective。D 为误差 0 减误差 1。精确平局按原 fixed bit，production 继续使用包含等号的 1e−6×(1+最大绝对损失) 近似平局。v5 用 logits argmax，并列给 0。仅当 FP64 p1 舍入到 .5 而 margin 为正时移至向上相邻值。E_day 直接重放原验证 MAE、BA 锁与 force 常数，严格大于阈值才选 1。MAE/ST 分数没有校准保证。
- GLOBAL 沿用验证流入锁，四状态共用该选择。另给训练常量和验证 task 常量。融合在验证上用专家 1 权重 0 到 1、间隔 .05 核对，单独计算。TimeE 取 v5 对齐的 Base 配对表，只有验证和测试流入。ROAD-VOTE 按目标精确赢家多数，ROAD-production 按生产标签，ROAD-COST 直接按训练道路平均 D。直接按预测 D 决策时严格正值选 1，并列选 0。选择性切换在阈值处保留默认专家。正式路网必须同序同集，遇到未知道路拒绝对齐，不能按位置猜测。离线查表若某条已知路无支持则退至全局。
- TIME、STATIC、OBS、ROAD 和 +CANDIDATE 各表的条件与父级顺序见 design.TABLES，依次追加字段。STATIC 只用已核实的有向图入度、出度，未推断道路等级。两套方案依次为最小支持 20、伪计数 50、原 D，及最小支持 50、伪计数 200、按训练 |D| 的 .995 分位对称截断。根为相应全局均值。低支持直接回退父均值，其余取 (组内和+伪计数×父均值)/(支持+伪计数)。验证以原始未截断目标选方案，平局留先。每列索引从零开始，按字段顺序以 widths 为进制从左至右折叠。parameters 中按 目标_方案序号_字段序列 查分数，后缀 _n 查支持。detail 中 cells 表保留出现的条件、支持、预测 D、实际 D、误差和相对道路收益。
- 两个岭回归分别用 PRE 和 PRE+POST，按训练道路内去均值联合消去道路固定效应，以路内标准差缩放，平方误差和加 1000 倍标准化系数平方和。锁中为原单位系数和道路截距。没有将道路标签均值作为二阶段特征，不做目标编码。训练指标为拟合内描述。两目标独立拟合，以各自验证代价最小锁定输入侧、后置方法和 v5 原验证流入最佳方法。平局保留声明顺序。
- PRE 用末步四量、速度及快照数，count=0 时速度为填充值，联合 available 标记，速度分箱独立缺失组。12 步摘要含有效率、流入零比例、count 和、均值、标准差、末步减前 11 步均值、流入同类差、末 3 步减首 3 步流入均值、流入标准差和末步流入减流出。时间含 TOD 正余弦、arranged_rest 和早晚高峰。period 1 为 [07,09)，2 为 [17,19)，3 为 [22,06)，0 为其余。POST 追加 final 流入两值、有符号差、绝对差和两支投影绝对修正，order 表示预测 1 大于预测 0。使用后置规则需要双候选。
- observed 为末步观测流入 0、1–2、≥3，zero=1 表示零。density、trend 分别按有效比例、流入趋势。连续量按训练四分位去重右闭分箱，真值零、速度缺失、局部流量比例分母为零分别单列 0 组。真实四量、计划 p、观测与真实流入比、gap、真值几何和赢家仅事后解释。局部观测比例不能当成逐车采样概率。geometry 组 0 同高估，1 同低估，2 夹住真值且预测 0≤1，3 其余。训练仿射拟合仅用于诊断，预测 0 方差过小时斜率留空。
- inflow 和 task 各自在 GLOBAL、ROAD-COST 两种默认下计算预测切换收益。默认 0 时取预测 D，默认 1 时取其负值。PRE 取验证最佳条件规则、ROAD-TIME-OBS、ROAD-OBS、联合岭和 ROAD-COST 去重，POST 取联合查表与岭。两者各自按默认选择，再跨默认按验证总成本选择 any。测试沿用锁定的规则、默认和阈值，不匹配覆盖率。
- 保留原顺序 none、0.1%、0.5%、1%、2%、5%、10%、20%、50%、all。中间档用验证分数 1−覆盖率分位。末尾独立候选 `point_id=zero` 预先规定 `threshold=0`，不指定覆盖率（requested 留空），同样参与验证选择。数值阈值均用预测收益严格大于阈值才切换，等于阈值整组留在默认。threshold_sign 标记 positive、zero、negative 或端点 none、all。负阈值和全切换的 allows_nonpositive 为真，可强制切换预测收益非正的样本。预测收益为正也可能产生实际损害。
- selection.json 每条曲线的 point_ids、thresholds、validation_gain 一一对应。选中项记录 default、name、curve、point_id、index、阈值属性和验证代价。parameters.npz 仍只保存拟合查表数组，由 parameters_sha 绑定。阶段签名包含 PLAN 和源码摘要，旧收据不能复用。评分只对数值边界排序去重，以左插入位置统计严格超过的边界数，再还原各档身份。相同分位阈值及与 zero 重合的档位各自保留。QC 逐曲线核对各日期和 pooled 的 11 个点，并核对零阈值逐日期采样块的切换数及净收益。图中原档连线，菱形为 zero，圆圈按验证锁的 point_id 标注。
- selective_switching 用全量 support 计算实际 coverage、benefit、harm、net 和 cost（流入 MAE 或 task 代价）。beneficial、harmful 按切换后的实际正、负收益计次，精确平局两者都不计，correct 仍按 fixed bit 判断。net 为 benefit 减 harm，等于 default_cost 减 cost。default_recovery 为 net 除以默认至 Oracle 的空间，recovery 以 GLOBAL 为参照。switch_space 为切换内原默认到行 Oracle 的条件空间。
- pooled 以原始充分统计量合并，WAPE 为百分数。vs 为当前减对照，收益为对照减当前。空间 ≤1e−10 或缺类时相应比率留空。macro_metrics 单列对象等权。逐日逐采样、按日和按采样分别为 daily、date、seed。分解表 category 按默认与路由相对精确赢家的四种组合，cost、oracle、regret、gain 已除以全量支持，精确平局可有错选且代价为零。高代价严格超过原验证流入 gap q75，验证 q90/q95/q99 和分数十分位保留并列边界，右闭，空组不输出。
- sampling_stability 的 agreement 为严格同号最大票数，0 表示有精确平局，high_draws 为五次中高代价次数。sampling_pairs 的 sign_product 为 −1 翻转、0 平局、1 同号。分组 Oracle 和测试热点仅事后解释。代价集中度按组总 regret 降序、并列原序，组数向上取整。validation 排名在锁中，TOD 排名索引加 11 得绝对时隙。road_id 必须按字符串读取。detail 下 NPZ 每列同名数组，无 pickle，分母为 support，贡献列已按全侧加权。figures.json 绑定图源和图文件 SHA。每个条件分区独立核对支持和可加性，不应跨分区求和。
- within_road_stability 只比较同日、同采样 seed、同路相邻 5 分钟。分母为全部相邻对，每路每日期采样块 276 对。high_missed 要求当前 gap 严格超过该目标锁定阈值、精确赢家改变、路由未变且当前选错。winner_change 按精确赢家 bit 判断，前一刻精确平局时 fixed bit 也可能造成变化，不能据此认定功能切换。sign_change 含进入或离开零，strict_sign_flip 只计 D 两端非零且异号。production 近似平局标签另计。
- hotspots_by_date 逐日汇总。设当日采样数为 S（训练 1，验证和测试 5），道路、TOD、道路×TOD 的单元支持数依次为 277×S、1406×S、S。组合表按道路优先、每路 slot 11–287 排列，紧凑位置为 节点序号×277+(slot−11)，与原始日块的行号分开。

## 选择性收益的读法

在同一对象、split、目标和完整支持上计算以下收益，正值表示代价下降。

|字段|输入侧 PRE 的计算|
|---|---|
|static_gain|cost(GLOBAL) − cost(ROAD-COST)|
|within_road_dynamic_gain|cost(ROAD-COST) − cost(select-pre_ROAD-COST)|
|overall_policy_gain|cost(GLOBAL) − cost(select-pre_any)|

POST 将两项选择策略中的 pre 换为 post，依赖双候选预测。any 可以选择 GLOBAL 起点，整体收益不一定等于静态与路内动态收益之和。道路起点零切换的路内收益为零。正收益对象数按对应字段严格大于零统计。日期为重复单位，五次采样共享同一训练模型。

summary.csv 与 REPORT.md 列出两目标测试收益和两种信息集。summary 中流入 PRE 用上表字段，POST 的两项策略收益加 post_ 前缀，task 在相应字段最前加 task_。pre_any_vs_road_gain 和 post_any_vs_road_gain 保留流入整体策略相对道路默认的诊断。rule_metrics、metrics_by_day_seed 和对象等权 macro_metrics 按 method 区分 PRE/POST，路内和整体收益只填对应策略且拟合目标与评分目标相同的行。旧 dynamic_gain 仍是任意方法相对 ROAD-COST 的差值，不能一概解释为路内切换收益。
