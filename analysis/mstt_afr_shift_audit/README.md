# AFR-Shift 全网偏差方向与专家间距增量审计

协议 `afr_shift_v2`，批次 `timee_afr_shift_cpu2`。只读冻结预测，在 CPU2 拟合小型统计探针。本文描述未来运行方法，未声明数据可用性或实测收益。训练、回放网络、调度 GPU 和更新既有批次均不在入口内。

## 后续另行授权时使用

在 CPU2 的 `exp/mstt-functional-routing` 工作树根目录，使用本机交互 Bash 已激活的 trafficflow 环境。保留本机输入、输出与临时根。代码根只覆盖当前会话。需要已有 NumPy、Torch、scikit-learn、SciPy、joblib、threadpoolctl、pandas、matplotlib 和 Git 环境。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset MSTT_AFR_DIRECT
AUDIT=("${CONDA_PREFIX:?需要 trafficflow 环境}/bin/python" -B -u -m analysis.mstt_afr_shift_audit)
O="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/timee_afr_shift_cpu2"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/timee_afr_shift_cpu2"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/timee_afr_shift_cpu2"
# 首次完整运行，前台等待至报告和交付完成
"${AUDIT[@]}"
```

如需分段，以下命令替代首次完整运行。到达阶段截止只说明该阶段完成。

```bash
"${AUDIT[@]}" --until prepare
"${AUDIT[@]}" --resume --until lock
"${AUDIT[@]}" --resume --until score
"${AUDIT[@]}" --resume --until report
```

在另一已设置 O 的终端查看状态或请求停机。控制器检查 STOP 后停止派发并排空在途任务。盘点在频率边界停，交付已开始时等本次交付结束。确认进程退出后再移走停止标记。

```bash
cat "$O/status.json"
# status 的 session 指向本次操作目录，其中有 events.jsonl 和各阶段 JSON
touch "$O/STOP"
# 确认已停止后
mv "$O/STOP" "$O/STOP.$(date +%s)"
"${AUDIT[@]}" --resume --jobs 8 --cpus 64
# 只有另获授权提交真实产物时才可执行
"${AUDIT[@]}" --resume --until report --commit-results
```

- O 下 `controller.lock` 由控制器和子进程共享。operations 保存各次清单、状态、心跳、失败证据，barriers 封存全局锁，reports/代次保留未拆分原件。T 下按阶段、频率、折或日期、签名和代次保留请求、worker.log、output、收据。保留 T 供恢复。失败先查 status 的 errors、running 和相应 generation 的 failure.json。恢复原来源后使用同批次 --resume。新启动拒绝覆盖。
- `capacity.py` 沿用 CPU2 的 affinity、cgroup v1/v2 和 MemAvailable 下限。算子最多 120 核且留一核，--cpus 和 --jobs 可降低预算。prepare/test 最多 16×2，历史与无拟合统计最多 12×1，按频率和折拟合 8×15，逐日评分 24×5，跨日 16×1，报告 1×4。进程绑互斥核，BLAS、NumExpr、Torch inter-op 限一线程，HGB 可用分配的 OpenMP 线程。线程数为上限。控制器单线程，预留 max(128 GiB, 有效总量 15%) 和 8 GiB，worker 合计不超过 960 GiB。逐日投影和评分每进程预算 24 GiB，排序和配对 32 GiB，拟合及报告 48 GiB。内存、在途预留、峰值 RSS 或按设备合计的磁盘预算不足会限流或阻断。详见 resources.csv、execution.json 和最终 status。
- 首次与恢复均重新盘点文件身份、代码、版本、PLAN、参数及上游收据。按频率绑定来源，失效的收据及依赖它的任务重建。全局锁变化会使依赖它的测试和评分失效。仅交付失败时保留同一已验报告。局部失败见 operations 下 QC.json、availability.csv 和 BLOCKERS.md，独立成功的任务保留在 T，完整验收失败退出非零。STOP 退出码 3。
- G/代次按 artifact_manifest.json 核验后交付。单片至多 89,999,999 字节。大文件按 parts 数组顺序在 Git 外二进制串接，先核对各片 bytes、sha256，再核对完整原件同字段。默认不提交。显式提交只暂存完整代次，拒绝无关暂存项并核对索引 blob，不 push。不交付训练输入、checkpoint、可执行的 joblib、临时缓存或日志。

## 来源、单位与边界

设计入口为 `design.PLAN`，任务图由 `pipeline.graph` 按训练 b 可用频率展开。实现基线 537d90388a5cd41a94215cf7b78d8716659db0e6，修复基准 9b1dca46。v2 更改 PLAN 和参数列序，原签名失效。清单保留历史路径和签名，输入按 input、结果按 output 在打开前重绑定。source_manifest 含实际路径、SHA、字节及文件身份、权重与原日块引用。

- `source.py` 对照 v5 提交 4eabd95b5ad916b678e283bb86032b726e1ddc64、代次 c38abd46e6174bf9a72980c051350e3d。C 是 FFN 竞争，E 是 head 竞争。C_1h 的 56 个 v2、9 个 v3 日块分别按清单读取。物理候选来自 final 的两支流入，原 router 来自同档 route。可选 decisions 只在旧决策复核使用。旧 CPU2 代次 6e36dd6ae4f9424dbe2f1e9d5e1773c4 的 geometry 只供复核。
- T 表示独立 Temporal Mix E，实验 state_aux_gate_tod8_jointhour8_projected_all。按 RUNS 和 LOO 代次 20261219T222920_0f956da2 的 baseline 绑定主最佳权重。对照 main 的三块 E 与正式 pred_raw 的流入，逐键完全一致。LOO 的 obs 两列分别为流入与速度计数。仅一份预测可用时记录 formal 和 loo_parts。正式 train 只接受同 run 的 predictions/seed_42/train.npz 和 train.identity.json，各侧预测有身份文件时核对 run_id、checkpoint_role=inflow、checkpoint_sha256、seed、split、sample_count 和实际轴。缺少任一必需身份时标记 train_timee_unavailable，跳过对应 train_fit，保留训练宽度和验证主线。身份冲突阻断相应来源。不会补前向。
- 正式静态文件齐备时，按 SHA 绑定同一 run，逐轮核对零基 0–99 的 selection_value 与 val_inflow_mae，并与可用最佳指标及最早最小轮次核对。旧 validation_seed_*_mae 是四状态整体指标。五列 inflow 齐全时核对等权均值，部分列阻断。可选 monitoring/health.jsonl 按 run_id 和 epoch_index 核对五采样流入、样本数和选模值，文件摘要、读前读后身份或缺失状态进入来源签名。source_manifest 的 selection.five_seed_source 和 unavailable_epochs 标明逐轮证据。仅有聚合量的轮次保留聚合检查。验证配对使用已绑定的 validation_sampling_metrics.json，逐采样对照逐日流入 MAE 的均值，五采样均值对照最佳选模值。历史比较用相对容差 1e−5、绝对容差 1e−8，回放用绝对容差 2e−5。
- `pairing.py` 按官方 split 日期和 arranged_rest 配对。模型、日程和训练抽车种子均为 42，三者含义独立。训练 20 日，验证 4 日、测试 5 日各 42–46。12 步 5 分钟重建末步，horizon=0，independent_fcd_v1。每天 slot 11–287，1406 条原始字符串道路。行号 (slot−11)×1406+node_index，sample 为 split 内索引。共 520 个双专家日块，验证测试 360 块，共享 b 只计 180 块。四状态顺序为 I、O、N_start、N_end。速度计数为零时按缺失处理。保留零流量、负预测及下界异常。
- 官方全日 0–287 训练均值稳定排序得十分位，L/MID_ROADS/H 为 1–3、4–7、8–10。训练路小时水平和 D_hist 只用 11–287，0 时仅一个 slot。令 m=(p0+p1)/2，M=m−b，D=|p0−p1|，w=D/2，r=y−b，e=|r|，q=0.6744897501960817√max(b,0)。FP64 计量为辆／道路／5 分钟。bias=mean(pred−y)，净降为基线绝对误差减方法绝对误差。
- prepare 解码训练与验证，建历史表、无拟合统计及抽样索引。lock 同步按自然日留出，val_lodo 每折余下三个验证日拟合。val_refit 四日拟合后只对测试评分。可选 train_fit 使用训练内预测，单列偏差风险。所有配置及共享 T 锁齐才可解码测试。score 含测试配对、各方案全量评分和跨日比较。report 汇总、检查、绘图、交付。历史模型曾在验证选权，测试曾参与研究设计，五次抽样共享日程和真值，只作探索性判断。

## 估计与复算

`features.py` 分离 Visible 和 Labels。B0 含训练静态水平、日历和 b。窗口按 slot 和日型直接构造一套 clock/sin、cos、hour、rest。道路组只聚合道路相关量。路级探针拼接本地非日历列及含公共日历的窗口列。条件残差单独使用一套日历。封存检查日历语义唯一、六种 H 来源的 B0 一致及 HM 与 HL 的共同模板仅供体不同。B1 加末步六量、速度有效率、计数与流入变化、波动、趋势、净流量及每步组统计。速度按计数加权。各组相对偏离 (Σobs−0.10Σb)/(1+Σ|b|) 单独求分子、分母和差。HM、HL、HML 分别允许 H 加中、低、中低两组。onlyM、onlyL 保留 H 的 B0。pooled 为全网摘要，groups 对全网目标加 L/MID_ROADS/H 分组摘要。@H 仅开放 H 专家。TimeE 已有跨路混合，比较只解释新增摘要。

M、W、MW 分别添加位移、宽度、两者。Mh 为训练或当折的平均 M，Dh 为训练平均 D，Dd=D−Dh，Dr=Dd/(1+Dh)。Ma、Da 分别为 M、log1p(D) 减去以路级 B1 估计的条件均值。Dma 额外控制 M。全局→流量组→道路→路小时→路小时日型，k=50，少于 2 天或 20 个物理点回退。再用同一物理键抽样拟合标准化岭残差。拟合行按整日交叉生成，评分行用完整拟合侧变换。训练内估计剔除本日。raw、hist、Ma、Wa、M_Da 等具体列见 feature_manifest。错日负对照固定目标 b、观测、标签和动作，换同型其他日期的 M 或 D 后重建输入。

### A 固定开方动作，先看 H

`controls.py` 单列真值诊断。随机半网按 42–51 的 default_rng 各自置换，两半交换供体后等权。上一窗首窗保持，swap_seed 按旧回放循环右移一位，目标 42、43、44、45、46 依次取 46、42、43、44、45，旧值 0.056918 只供诊断，错日先平均可用供体。forced 为观测大于 0.1 倍预测就上调，否则下调，无保持。空间块从最小未分配节点起按对称邻接和索引升序 BFS，每块最多 176 路，隔离时中组去掉块及一跳邻居，无供体保持。隔离不能排除共享车辆路径。

`probes.py` 和 `actions.py` 用目标路组各动作真实平均净降 G 作拟合标签。同窗共享下标，按保持、低、高、可选中点顺序取首个最大预测收益，保持值固定为零。岭回归为标准化加权均方加 0.01 倍系数平方和，截距无惩罚。浅树 40 轮深 3。主 λ=0.25，1 为敏感性。逐路 direct 用残差条件中位数，独立于组动作。H 只改 H。benefit 和 harm 为正负点收益的绝对和，net 为差，delta_mae=net/n，contribution=net/389462。changed_gain 分母为实际改变点数。

### B 风险

`risk.py` 事件为 e≥5。每拟合日按 BLAKE2b-64 大端值取 42|date|slot|road_id 最小 25000 键，保留全部抽样且权重为 1/S。全部评分用完整行。事件用 log_loss，单类给 (加权事件数+0.5)/(权重和+1)。e 均值、中位数分别用平方和绝对损失。树均 40 轮深 4，禁早停。ΔBS 为旧 BS 减新 BS。训练 D 非零四分位去重右闭，零另列且归入 Q1。top 10%、25% 向下取整，Q4 按实际数量，边界同分均摊。验证同折内排名，pooled_folds 合并分子分母。条件格在同路、目标小时、日型、观测 0/1–2/≥3、可选共同 b 十分位内，以格均值为界，比较两侧平均 e，全格支持加权。单日、少于 20 行及无变化格单列。宽度覆盖无保证，D 不代表方差。

`width_strata` 的 b_bin 按拟合折分别描述，附 fold、left_open、right_closed，份额分母为该折全体。detail/score 各评分日期的 bins.npz 保存折号和去重切点。跨日 matched 仅用同一套车辆数边界，val_refit 用四日重拟合切点，train_fit 用训练切点，val_lodo 只用训练 20 日采样 42 的固定 b 切点，记录 b_source 和 b_cuts。缺少训练 b 的 val_lodo 标记 cross_fold_not_comparable，保留不分 b 档的 parent 和原始 b 容差配对。

同物理键十对抽样，主同序率排除任一并列，half 只排除分数并列，误差并列计半。先键内汇总。同路跨日固定 slot、日型、采样，|Δb|≤0.5 和 ≤1，M 异常对有符号残差，其余对 e。跨折的模型分数填 cross_fold_not_comparable，原始 D 仍可比较。分母为零留空。seed_pairs_macro 和 date_pairs_macro 分别保留 rate、half、difference 的有效频率数与缺失原因。频率内须有全部计划日期，CE 还须两个 arm 齐备。

### C 固定信息换幅度

B1 与 MW 各用 HML 和 groups，对称尺度 sqrt、history、current 分别是 q、Dh/2、D/2。endpoints 用 M±D/2，按实际符号计方向。四动作统一加 M，全部改变量乘 λ。visible 重拟合 G，transfer 移用冻结开方下标，其预测列来自开方策略。action_reference 记录同键 visible 开方策略，逐窗校验下标完全相同。current−sqrt 的迁移行以该策略为基准，paired_effects 的 reference_kind、reference_value 标明引用。幅度图按 H／HML、ALL／groups 分图，图内区分实际净降与组级 Oracle 净降。negative 只作诊断。history 需历史统计，current、endpoints、四动作即使用 B1 也需当窗双专家。原始 raw 为主，lower 对两侧同做 max(0,obs,pred)。conservation 保持 TimeE 其余状态，按原权重做 x−(N_end−N_start−I+O)·((-1,1,-1,1)×weights)。权重或投影前四状态缺失时见 availability，不能推断可部署。后处理不重选动作。

## 交付索引

- REPORT.md 与 BLOCKERS.md 给主结论、缺项和复核条件。plan.json、tasks.json、fold_manifest、selection_lock、feature_manifest、source_manifest、execution 和 QC 均为 JSON。artifact_manifest 给文件顺序、字节、摘要、CSV 行数与列序。NPZ 中每个 NPY 头自带 dtype 和 shape。观测身份与逐日复核见 availability、pairing_qc、replay_qc、old_decisions。approximate 只对照历史近似值，先查频率、目标分母、slot、采样及 FP32 舍入。
- 以下表均为 CSV。baseline、seed_diagnostic、donor_controls、donor_macro、isolation 只作诊断。by_date_seed、by_decile、physical_qc 按频率、arm、侧、拟合、日期、采样、目标、来源、输入、探针、动作族、λ、动作数、执行方式、供体和后处理索引。direction 的 confij 是最优 i 和执行 j 窗数。action_cost 的 wrong 是负收益损失，missed 是未取得的正收益。candidate_comparison 区分历史方案、二选一 Oracle、随机期望、有保持逐点 Oracle、组级 Oracle 净降和实际净降。旧 blend 采用历史验证锁。
- 首表按 H／HM、H／HML、ALL／groups 列出 B1−keep 净降、B1−B0 观测增量、M−B1 中点、W−B1 间距、MW−M 条件间距、MW−B1 联合增量及 MW−keep 净降。HM 另列 MW−MW@H。方向与风险分开判断。
- `coverage.py` 从日期、采样、频率、arm、策略、探针和后处理枚举计划格，缺必需行时列出具体键。缺投影或训练 b 保留计划格，汇总用 support、cells、fraction 和 reason 记录可用率与原因。非完整估计留空表示 NA，不用于稳定性判断。q4_coverage 分列全侧和逐日逐采样的实际 Q4 数量以及 D 相对等量 b 的覆盖差，单位为百分点。
- risk、reliability_bins、equal_budget、width_strata、seed_pairs、date_pairs 依次给损失、十分箱、误差覆盖、分层及校准、采样与日期配对。cover 是误差份额，pp 为相对 b 的百分点差。日期对 removed 表示同步删除。summary 与 paired_effects 的 effect 越大越好，分别为净降、负损失或覆盖份额及对应新减旧差。先日内抽样等权、再日期和配置等权，T 四频一次，CE 八配置。非完整训练频率不报四频宏均值。drop_day 冻结预测同步删日，含去 28 日及两个日期段。high_influence 事后去掉各配置最有利的五条 H 路，H-keep 与 HM-keep 均以 H 为目标，分别使用 H 与 HM 来源，n_after 为删后分母。方向稳定需验证测试均正、测试至少三频正、逐一删测试日仍正。微小同向变化不代表实用突破。图同名 CSV 为底表。
- detail/score/频率/拟合方式-日期/采样/arm 下 points.npz 的路级数组为 [277,1406]，T 共享 b、obs、residual、b_bin，C/E 含宽度、位移和异常。event、mean、median、direct 后缀分别为概率、误差均值、中位数和有符号修正。日期前缀为负对照。windows.npz 键以 | 连接来源、输入、探针、族、λ、动作数、方式、供体，列依次为执行、最优、所有预测 G、所有真实 G、L/MID_ROADS/H 各自的原误差和、新误差和、净降和。roads 为主方案按路累计净降。detail/controls 或 diagnostics 下有空间掩码和逐窗供体下标与目标 G，半网键是置换序号、供体首节点、控制名。detail/cross 的 cells 按 ((road+1406×hour)×2+rest)×3+obs_bin 编码，matched 再乘 16 加共同 b 档号，切点见同文件 b_cuts。
- parameters/history 保存小时统计、支持和抽样索引。parameters/lock/频率/折/arm 的 fit.npz 按 models、transforms 前缀保存系数、标准化、常量列、树节点与初值、各内折历史及支持。selection_lock.json 列出日期、参数列序、单类标记和回退信息。重算沿用同一实现、依赖版本与来源 SHA。不得将测试输出反馈给拟合。
