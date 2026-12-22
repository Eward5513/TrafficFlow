# GPU1 四专家独立监督、分类器复训与配对审计

## 启动与恢复

在 GPU1 上使用 `exp/mstt-functional-routing` 的固定工作树。先按本机配置激活
TrafficFlow 环境，从含 `data_root.py` 的工作树根目录执行一次下列命令。控制器在前台运行，
请让这个终端或已有的持久会话保持打开。它会自行训练、发布、留存、审计和本地提交。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
unset MSTT_AFR_DIRECT
python MSTT/run_timee_loo_decoupled.py start
```

另一个同环境终端可只读查看进度。

```bash
python MSTT/run_timee_loo_decoupled.py status
```

异常退出后，按状态中的路径处理原因，在同一工作树和环境、相同代码版本下续接。

```bash
python MSTT/run_timee_loo_decoupled.py resume
```

- 控制目录为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_road4_loo_decoupled_12_v1/`。
  `state.json` 保存代码、计划与根目录摘要、批次、12 个 `jobs`、`workers` 进程身份、
  CPU、GPU UUID、日志、轮次、阶段、等待原因、失败、父摘要、发布与留存计数、交付批次和 SHA。
  `logs/` 隔离不同角色、频率、run 和尝试。已有批次拒绝第二次 start。
- 启动时复核 Git 分支、身份、路径与权限，核对 NFS 来源、设备和挂载读写模式。
  以设备为单位合并 mapped 缓存、12 份结果、预测、110 份快照、训练日块、CPU2 原件与工作树报告预算。
  正式审计前按已发布状态再估算。短缺时保留现场。CPU 预检子进程隐藏全部 GPU，严格加载四个旧父。
- GPU1 表示主机。允许的显卡受 `CUDA_VISIBLE_DEVICES`、空闲情况、显存和共享 UUID 锁约束。
  每个 GPU 子进程只见一张卡，使用 `cuda:0`。按 affinity、cgroup、可用内存、
  压力和剩余 CPU 分配核心，每进程至多 15 线程。CPU 日表每个进程一核。
  等待资源时约每 15 秒重查。控制器不抢占已有作业。
- 恢复先核对计划、数据来源、旧父和 PID 启动标识。已提交的 last 恢复同一 run 的权重、
  AdamW、调度、随机数和历史。末轮缺收尾走已有 finish 或零额外轮次恢复。
  只缺发布时补发布，已发布的结果复核原件和回执。损坏、冲突或缺乏可信断点时返回非零，
  保留路径和错误，不覆盖已有结果。
- LOO v3 的预测归档仅覆盖 validation、test。正式元数据 `sample_counts` 为 train 5540、
  validation 1108、test 1385。训练计数取同身份 `monitoring/loo_v3/manifest.json` 的
  `samples`，核对每轮样本索引和原有元数据。正常结束及重评估还核对本次数据包的
  `split_manifest.json` 摘要与三套计数。仅补验收、安装已有捕获、重评估都要核对主最佳与
  损失最佳的逐种子归档、身份文件和指标。缺训练证据、身份不符或数字冲突时停止。
  只有核验后的三套计数才随完成状态写入。再次恢复复用完整结果。
- 训练先写 `$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/<run_id>/<result_rel>`，由
  `task_runtime.publish_result` 按完成协议发布到 `$TRAFFICFLOW_OUTPUT_ROOT/<result_rel>`。
  相对路径保持 `xuancheng26/training_results_3s/datasets/variable_<freq>_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/<experiment_id>/seed_42/<run_id>/`。
  每项发布后独立调度 CPU2 核验。同一规范存储原位验收，异地用 rsync 续传且先查冲突。
  整树逐文件核对路径、字节数与 SHA-256，配套日志和发布记录另存 CPU2 的
  `xuancheng26/training_results_3s/operations/<批次实验 ID>/<run_id>/`。
  控制目录 `receipts/<run_id>.json` 保存 12 份独立回执。
- 审计使用首个 S1 的唯一 run ID 作为批次目录名。临时日块、工作单元完成清单和交付登记位于
  `$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/audit_loo_<批次目录名>/`。
  已完成单元复核 SHA 后复用，未完成单元可重算，已有文件必须逐字节相同。
  CPU2 按代次保存未删减原件。成功要求 12 项发布、12 份核验、四频率全覆盖、QC、报告与本批索引的本地提交。

## 实验与证据

[固定计划](../../MSTT/configs/road_class_experts/timee_loo_decoupled.json) 叠加在旧联合配置上。
旧证据取自 [20261219T222920_0f956da2](../mstt_timee_loo_ffn_softmix/report/20261219T222920_0f956da2/manifest.json)。
按相对路径、run ID、主最佳文件摘要和从 1 开始的轮次核对。30min、1h、2h、day
的 Joint 主最佳轮次分别为 38、96、96、73。TimeE 仅采用旧清单已配对的
`state_aux_gate_tod8_jointhour8_projected_all`。缺失或冲突在报告和 `E_issue` 中注明，
对应比较留空。按频率和划分核对完整配对，训练要求 42，验证和测试各要求 42–46。
验证和测试逐种子用回放的 final、raw 和真值重算 I、J，分别核对同一份
`<split>_sampling_metrics.json` 中的 `per_seed` 字段 `inflow_mae` 和 `objective_loss`。
任一指标缺失、非有限或绝对差超过 2e-5 时，该种子未配对。
任一种子未配对时，该划分的日表、汇总、主表、反例、单支收益、事件和决策均排除 TimeE。
已核对的逐点预测仍保留在原分片中，内部模型照常比较。日表与汇总 QC 的 `TimeE`
和决策的 `TimeE_support` 给出 complete、paired_seeds 及逐种子 issues。禁止用旧分数代替逐点预测。

|角色|每个频率的训练起点|实验 ID|主选择指标|
|---|---|---|---|
|S1|从头，四个完整独立 head 与 FFN，共享 TimeE、T/S 和投影|`timee_road4_loo_independent_s1_v1`|三支各自的 I 均值|
|R / LOO-Refit|旧 Joint 主最佳，严格载入后只清零原 router|`timee_road4_loo_refit_v1`|投影前融合，最终 I|
|S2 / LOO-Decoupled|同频本批 S1 正式主最佳校验后挂零初始化 router|`timee_road4_loo_decoupled_s2_v1`|各支先投影，融合后 I|

S1 与 R 初始就绪。每个 S1 独立解锁对应 S2。R 和 S2 只训练共享的 Linear(1152,4)，
共 4612 个参数，输入是 FFN 前归一化的完整 12 步特征。冻结部分始终 eval，在线 FP32 提取，
不落盘缓存。R 的共享投影保留对混合预测和末步特征的梯度。S2 的 raw 和 final 共用权重。
四个类 C0 至 C3 的道路数为 421、282、281、422，排除同号专家，三槽按真实专家编号递增。
每个窗口 4218 个监督项。S1 每批将有效项统一求均值、反传一次，最后 4 窗按实数计。

使用正式划分与官方日型，每天 277 窗，目标 slot 11–287。4 月 1 至 21 日去掉 9 日，
train 42 共 5540 窗。22 至 25 日 validation 每种子 1108 窗，26 至 30 日 test 每种子
1385 窗。训练抽样和模型种子均为 42，schedule 随数据集。验证、测试用观测抽样 42–46，
共享同一真值与训练结果。每频率三个划分依次覆盖 7,789,240、7,789,240、9,736,550 个道路点。

I 是物理量纲的最终 inflow 绝对误差，J 是 final 四状态 MAE 加 0.5 倍 raw 四状态 MAE。
raw 表示投影前。所有零值参加计算。五种子等权，主最佳按 I、损失最佳按 J，平局取最早。
`best_checkpoint.pt` 和 `best_by_loss_checkpoint.pt` 分别保留，同轮共用主归档，异轮另有
`by_loss/`。训练封存的测试文件在审计冻结前只作完整性检查。S1 归档 `pred_raw` 是
物理量纲的等权 final，`raw_pred_physical` 是等权 raw。常规四通道整体预测指标针对等权，
`candidate_inflow_mae`、`inflow_mae`、`objective_loss`、`selection_value` 针对候选，
`equal_reference_*` 单独复核等权口径。S1/S2 另存每槽候选和校正系数。

训练目录的 `expert_initialization.json` 中 `parameter_counts` 分列 total、frozen、trainable。
根据 `parameters` 和 `trainable` 逐名核算，与配置和正式元数据的 `architecture.parameter_counts`、
`architecture.total_parameters` 以及回放模型核对。S2/R 只训练分类器的 4608 个权重和 4 个偏置。
原 `parameter_count`、断点的 `model_parameter_count` 继续按可训练参数计。
`expert_initialization.json` 和 `monitoring/loo_v3/manifest.json` 描述参数、
初始摘要、父身份、组序、更新、直方图和快照。每轮 `online/epoch_NNN.npz` 提供 batch
大小、offsets、sample_index、target_slot、分支有效数 n、I/J、候选跨度 spread、
梯度 gradient/postclip、真实更新范数 change、lr。S1 的 candidate_sums 为类 × 槽 ×
[I, final MAE4, raw MAE4] 的和，路由任务另有 cell、hist、decision、qc 和 routing。
快照包括初始、首轮第 1、2、4、8、16、32、64、128、256 次更新和全部 100 轮末。

## 交付字段字典

- 根目录 `manifest.json` 记录数据、代码、预算、模型、父身份、回执索引、进程与资源。
  `qc.json` 包含每频率、划分、种子的覆盖、指标、参数量、最大差与位置。reductions 汇集
  `summary/<split>/qc.json` 的日表与汇总行数、路由与事件分区、全网机会总数、分解和切换核验。
  日块 `day.json` 记录各表行数。新表沿用相同的分片、摘要、复用核验和独立审计提交流程。
  `VALIDATION.md` 和 `frozen.json` 在测试回放前固化计划、模型摘要和判断。
  `REPORT.md`、`decision.json`、`main.csv` 与分频率报告按同一口径汇总。
  主表中 S1 候选选模和 S1 等权参考单列。比较中 gain = 参考误差 − 当前误差，正数改善。
  bias 或 signed = 预测 − 真值，负数低估。paired 的 I_contribution 和 J_contribution
  为组内当前误差减参考误差之和除以全网点数，负数改善。
- 以下路径相对 `<频率>/`。`network.npz` 给出原路序字符串 road_id、cls、decile、
  eligible[1406,3]、训练期 zero_ratio 和 zero_bin。零比例箱依次为 <90%、90–<99%、
  99–<100%、100%。`main/<split>/<seed>/windows.csv` 给出 sample_index、date、
  target_slot、dow、rest。rest 为官方休息日标志。`replay.json` 的 location 首项为
  sample_index，随后为道路序号、按字段适用的槽或通道。重组 raw/final 最大差 2e-4，
  聚合 I/J 差 2e-5，权重和误差 1e-6，屏蔽项为零，物理守恒残差上限 1e-3。
  验证和测试的 metrics 按角色及异轮的 `loss_<角色>` 分开。`archive_maxima_keys` 指向
  maxima 中各自的归档误差及位置，涵盖预测和该模型保存的候选、校正系数与路由权重。
  主最佳与损失最佳同轮时共用主归档。`archive_delta` 和 TimeE 的 `E_archive_delta`
  均按 [I, J] 记录与正式指标的绝对差。训练或该种子 TimeE 未配对时 `E_archive_delta` 为 null。
- `panel/windows.csv` 覆盖 train 和 validation 42 每天的 slot 36、96、144、216、252。
  `panel/<角色>/` 的 history、winners、curve、online、steps、epochs、routing、dominance
  分别保存历史、主次最佳、eval 面板、在线类专家统计、新任务更新、轮汇总、面板路由和连续
  主导轮数。S1 无路由。历史 epoch 从 0 开始，快照名与主次最佳轮次从 1 开始。
  Top-1 并列平分。tie 是该专家参与最大权重并列的比例，group_tie 是组内最大权重并列比例。
  entropy 是逐点自然熵均值，effective 是 exp(H) 的均值，group_entropy
  是平均权重的熵。dominance 和决策的 concentration 用 top1_leaders、weight_leaders
  分别列出 Top-1 份额和平均权重的全部领先专家。expert、weight 沿用 Top-1 首个代表及其权重，
  leading_weight 为类内最高平均权重。dominant 和 weight_dominant 分别计两种唯一主导的
  连续轮数，并列打断对应记录。两项各自跟踪 90%、95%、99% 阈值。
  `panel/gradient.csv` 和 `conflict.csv` 在严格重载第 1、5、20、50、100 轮 S1 后，
  对每个固定训练窗口隔离求导。按同一全网分母构建类 × FFN / head 两张 4×4 矩阵。
  masked 为结构屏蔽，zero、unconnected、nonfinite 分列。共享 T、S、投影仅报告
  C3/C0 有效梯度对的余弦。诊断不参与训练。
- `daily/<split>/<date>/<seed>/` 的 support 表含组支持及按原路序和窗序 packbits 的十六进制位图。
  group / level 表示分组和编号。obs 按当前观测 inflow 分为 0、1–2、3–4、5–9、≥10，
  编号 0–4。count 单列速度计数。cls_obs 编码为 10×cls + obs 箱号。
  C3_obs_ge5 为额外重叠组。period 以 06、10、16、20 时分割为五段。true_zero 指真值为零。
  metrics 给方案误差，paired 给同点净收益、正收益和损害绝对量，cases 记录极端配对点。
- 日表和 `summary/<split>/cases.csv` 按 candidate、reference、metric、extreme
  分列最大损害点和受益点。harm 要求 gain 严格负，benefit 要求严格正，缺该方向时
  present=0，点位和误差留空。相同极值依次按日期、seed、窗口、原道路顺序取首点。
  干预的 reference 为原学习融合角色，action 为干预方式，expert 为全局编号，
  expert_slot 为本路有效槽，weight 为原权重。slot 仍表示目标时隙。
  candidate_error 与 reference_error 保存该道路点干预后与参照的 I 或 J。
- `experts.csv` 按 family、expert 记录机会、四通道误差、胜率和领先量。
  pairs 按同族共同允许集合统计差异分位数、残差相关、异号与 I/J 胜负。两表每个候选族只算一次。
  I、J 分开排名，wins 并列平分，tie 只计该支参与最佳并列，group_tie 计组内最佳并列。
  gt1 要求次优误差减最优误差严格大于 1。gt1_gain 是这些点的单支领先总量。
- `utilization.csv` 按 family、role、expert 统计，按每路 eligible 将三个局部槽映射到全局专家。
  Joint 候选分别匹配 Joint_w 和 R_w，S1 候选匹配 S2_w。opportunities 为该专家允许点数。
  weight、top1 为权重与平分并列的 Top-1 份额之和。ties、group_ties 分别计该支和组内最大权重并列。
  每项指标的 gt1 等于 hit_gt1（唯一最大）、tied_gt1（参与最大并列）和 missed_gt1（低于最大）之和。
  group_tied_gt1 另记这些点中组内最大权重并列。miss_share 分母为允许点，miss_rate 分母为显胜点。
  正文按 I/J 使用 `mean_*_miss_share` 和 `mean_*_miss_rate`。汇总中的 `*_miss_rate_seeds`
  和 `*_miss_rate_missing_seeds` 分别给出显胜点分母为正的种子数和不参与的种子编号。
  零次漏选且有显胜点计为真实零。原始计数与未加 mean_ 的合并比例留作复核。
- `joint_hits.csv` 按 metric、expert、outcome 将旧候选显胜点分成 both、only_R、only_Joint、
  neither、tie 五组。任一侧最大权重并列时优先归 tie。advantage 为单支领先总量。
  用同点实际融合误差 Joint−R 计算 benefit（正收益）、harm（损害绝对量）、gain（净收益）及
  network_gain（净收益除以全网点数）。只在同一目标内对互斥组求和。
- `events.csv` 按候选族、角色、final/raw、事件统计。每个阶段的 under 为 hi < y，
  over 为 lo > y，covered 含两个端点。Joint 与 R 共用旧候选掩码。每行所有方案固定同一集合，
  方案名前缀下的 I、signed、under、gap 分别为绝对误差和、偏差和、低估次数、正低估缺口和。
  other_stage 对照另一投影阶段。共同低估行的 other_stage 和 other_family 分别以另一阶段和
  另一候选族同阶段为参照，added、lost、common 计组内新增、退出和交集点，upper_deficit
  为该参照候选在本行事件上的正上端缺口和。incidence 的分母为组内全部点。
- `event_experts.csv` 在同一事件内按 family、stage、event、expert 各计一次。
  只有该支允许点进入 opportunities。mean_I、mean_signed 是该条件下的 I 与 Bias，
  under、gap 计低估次数与缺口。I、signed、gap 的 contribution 均用全网点数作分母。
- interventions 的 single、remove、boost10、boost25 分别为单选、移除后重算 softmax、
  向单选权重移动 10% 或 25%。rule 表示有 F3 选 F3，否则选 F2。best_evaluated 是每点
  有限方案中分别最小的 I/J。fixed 按 train 42 每类最低单支 I 选择。class、road、schedule
  是 train 42 的类、道路、道路 × 小时 × 日型平均权重。缺小时格回退道路均值，训练覆盖全部道路与类。
  `main/train/42/*_reference.npz` 和 `fixed.json` 保存训练期定义。
  决策的 interventions 对 Joint、R、S2 各自的四个专家、四种干预和 I/J 列出同点
  benefit、harm、gain 总量。mean_gain 和 network_gain 分别按允许点与全网点归约，
  positive_days 为当日种子等权收益为正的天数。harm_case、benefit_case 缺相应方向时为 null。
- `road.npz` 和 `hours.npz` 保留道路级与小时级候选、权重和误差。
  日目录 changes 比较同路相邻 slot 和同点全部种子对。`summary/<split>/changes.csv` 另含同路
  同小时同日型相邻日期的逐日配对。changes_summary 按轴、角色、I/J、all、gt1 或 obs_changed
  汇总。gt1 要求两端均显著胜出。ties、best_ties 分别计任一端路由、最佳并列，any_ties 取并集。
  comparable 要求四个选择均唯一。switches 仅要求路由唯一，best_switches 仅要求候选最佳唯一。
  simultaneous_switch 在可比集合要求两者都变。to_new_best 还要求路由命中后一个最佳，
  both_correct 进一步要求前一个也命中。both_correct_comparable 另计所有可比对中的两端命中。
  S2 的 previous_weight_gain 固定后一点候选，取沿用前组权重的误差减实际误差。
  跨日期用前日对应小时的平均权重逐点重组，再按小时平均误差。跨种子变化涉及整个观测窗口。
  switch_gain、simultaneous_gain、to_new_best_gain、both_correct_gain 各以对应集合计算。
  `changes_seeds.csv` 先按 left_seed、right_seed 合并各日各类的分子分母。相邻时段和跨日期
  两列种子相同，跨种子则为不同种子的十个组合。mean_simultaneous_switch 分母为 comparable，
  后两项命中比例以同时切换为分母。changes_summary 保留计数总和，mean_、sd_ 对分母为正的
  种子或种子对等权计算，`*_units` 给出有效个数。种子对共享观测，不能当作独立重复实验。
- 其余日表按点合并为 `summary/<split>/*_seeds.csv`，再等权计算各表 mean_、sd_（样本标准差）、
  positive_seeds、positive_days、daily 与逐自然日删除范围 drop_min/max。n 为原组点数，
  有 opportunities 时以其为有效分母。空值或 missing 表示缺支持。分母 ≤1e-10 的比例留空。
- 全网贡献（`*_contribution`、`network_gain`、`*_network_gain`）按日、种子或整个划分
  的全网道路点数归约。只有核对该方案全部种子、日期的全网覆盖后，才将种子内空组的
  贡献计零。组内均值仍缺支持，seeds、missing_seeds 反映组内支持，贡献字段的 `*_seeds`
  包含全部预定种子。汇总 QC 核对贡献的逐种子均值与总量除以全网点数一致，并按
  `contribution_partitions` 中各互斥分组分别加回全网值。重叠组 C3_obs_ge5 不参与加总。
  metrics 的 I_share、J_share 以该方案相应全网误差总量为分母。分母有效时空组份额为零，
  mean_ 为逐种子份额等权均值，无前缀的份额为全划分总量比。
- oracle 表中 single 为最优单支，mix 为投影后凸组合最优，extra 为 single−mix，
  missed 为学习误差−mix。I 将真值截到候选区间，沿顶点与边求最优权重范围。
  J 使用同一组权重，在 float64 分块枚举八条残差零线和三条边的交点，
  平行或退化对计入 degenerate，可行容差 1e-10。Joint/R 的
  `post_projection_counterfactual` 仅代表改变融合位置的反事实。事后真值最优不保证可实现。
  R 与 Joint 的差异还含额外优化预算，S2 与旧模型同时改变监督、预测头和投影顺序。

### 验证判断与测试复核

每频率报告按类列出主导份额和权重，并在最大权重至少 0.95 的点上，分别核算相对训练期
同路同小时同日型静态权重的 I/J 净贡献。负值代表同点净损害。R、S2 对 Joint 的实际误差
改善另列。全点 I_mix 包含共同高估和共同低估，I_learned−I_mix 表示剩余权重差距。

C3 整体、观测 inflow ≥5 和五个观测箱固定在 S2 final 共同低估点。upper_gap = Σ(y−hi)，
weight_gap = Σ(hi−ŷ)，两项之和按点和总量核对 event_deficit = Σ(y−ŷ)。
两项 share 均以这一事件的 event_deficit 为分母。contribution 以整个划分的全网点数为分母。
日表与汇总表的未加前缀比例均按原始和重算，mean_ 比例按有支持种子等权。
正文报告种子等权发生率，并将两项份额的种子等权均值、有效种子数与全划分总量比分列。
Joint/R 使用非线性重投影，不能套用上述凸组合界或由双向范围外误差推断观测噪声的因果作用。

`decision.json` 中 F1、F0、F2、F3 将 before/after 单支能力与 routes、joint_hits 分开。
C3、changes、high_weight_effects 分别保存条件事件、切换与高集中点证据。
S2_contributions 分列 C3、真值为零、C3 观测 ≥5 和五箱相对 Joint、R、可配对 TimeE 的
全网 I/J 差贡献。这里按 S2 减参照计算，负值为改善。重叠分组不相加。
方向建议仅使用验证集 C3 观测 ≥5 的 S2 final 共同低估事件。五个种子须分别满足发生率 ≥1%、
主项份额过半且该项全网贡献 ≥0.001。优先复核上端还要求同点 S2 raw 和 Joint final
各有过半点低估。优先复核权重还要求同点等权与固定单支 I 均更低。
这些阈值用于筛选复核方向，不能解释为统计显著性。缺支持或种子不一致时写“无法区分”。
`frozen.json` 保存判据和逐频建议，测试只按锁定口径列出逐种子复核结果。

### 逐点复核

`main/{validation,test}/<seed>/<date>/points_NNN.npz` 每件可独立读取。按首窗偏移排序，
沿第 0 轴拼接恢复该日 277 窗。CSV 分片按无后缀、_001、_002 顺序读，分别使用表头。
根目录 `shards.json` 给出文件字节、SHA-256、原名、分片位置及 NPZ 的 schema 索引，
schema 列出 dtype 和 shape。窗口由 sample、slot、rest、dow 标识，道路轴与 network 一致。
y 为四状态真值，obs 最后一轴是当前 inflow 和速度计数。状态顺序 inflow、outflow、
accumulation_start、accumulation_end。预测末两轴为 [final, raw] × 4 状态。

`Joint_candidates` 供 Joint/R 共用，`S1_candidates` 供 S1/S2 共用，额外的槽轴长度为 3。
`coefficients` 为新候选的投影校正系数，final−raw 为实际校正量。
`Joint_w`、`R_w`、`S2_w` 仅保存依 eligible 排列的三个有效权重。同号项补零。
角色名直接给出对应输出，S1 表示等权。E 仅配对成功时存在。`loss_*` 仅异轮时另存。
`<角色>_equal/class/road/schedule` 和 `<角色>_remove/boost10/boost25` 保留真实前向，
后三者的槽轴指定被干预的专家。旧模型每次都重新投影。单选直接索引 candidates。
`oracle_*` 属于新模型，`post_projection_counterfactual_*` 属于旧候选。
w_min/w_max 是 I 最优的权重范围，I_kind 的 0–3 分别对应唯一顶点、单支或混合都可、
必须混合、任意权重等价。J_w 为确定性代表解，J_I 为该解的 I。

以下示例在报告批次目录按字符串道路 ID、日期和 slot 查询。示例用路序首项演示 ID 来源。

```python
from pathlib import Path
import numpy as np

freq = Path("30min")
with np.load(freq / "network.npz") as net:
    road_id = str(net["road_id"][0])
    n, = np.flatnonzero(net["road_id"] == road_id)
    experts = net["eligible"][n]
for part in sorted((freq / "main/validation/42/2023_04_22").glob("points_*.npz")):
    with np.load(part) as points:
        hits = np.flatnonzero(points["slot"] == 96)
        if len(hits):
            i, = hits
            w = points["S2_w"][i, n]
            pair = points["S1_candidates"][i, n]
            print(road_id, experts, points["sample"][i], points["obs"][i, n])
            print(points["y"][i, n], (w[:, None, None] * pair).sum(0), points["S2"][i, n])
            break
```

## CPU 离线精简

仅对已逐件核验的归档执行。输入为输出根下保留原层级的报告批次，旁边
`archive_meta/<批次>/` 含独立的 `receipt.json` 及 `receipts/<run_id>.json`。
回执记录 `status=verified`、batch、base、files、bytes、shards_sha256、missing 和 conflicts。
先在隔离工作树提交提取器。入口只读原件和身份文件，不载入模型，不调用训练控制器。
由调用方提供批次、归档目录、输出目录与工作目录。示例在仓库根目录运行。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
batch=20261221T193721_67f2d743
report=analysis/mstt_timee_loo_decoupled/report/$batch
python -u -m analysis.mstt_timee_loo_decoupled.compact --batch "$batch" \
  --source "$TRAFFICFLOW_OUTPUT_ROOT/$report" --output "$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_timee_loo_decoupled/$batch/extracts/v1" \
  --work "$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/.compact-work/$batch/v1" --workers 6
```

输入归档完成后保持只读。中间统计按清单与逐点代码摘要复用，每个评估日五个种子
组成一个断点，完成标记含中间文件摘要。失败后在输出目录尚未生成时原命令可续接。
复算使用 CPU2 上新的独立代次目录，暂存和输出均在封存原件树之外。原训练日表只作汇总，不要求训练点分片。
原始结果与精简结果不可混放。只在片序、身份、数值闭合、解压回读均通过后发布新目录。
输出索引见 输出目录的 manifest.json，原验证决策和事后诊断的口径见 输出目录的 README.md。

## CPU2 三支候选与融合系数复核

在本分支的 CPU2 工作树使用已有 TrafficFlow 环境和系统 g++。这个入口只读上面的主最佳逐点分片、训练身份与静态参考，以及已经验收的历史观测和联合冻结清单。它不调用训练、模型、旧控制器或旧全量审计。资源充足时可在独立 tmux 会话执行。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -u -m analysis.mstt_timee_loo_decoupled.fusion.run --workers 24
```

首行给出独占新代目录。联合原件保存在输出根下
`xuancheng26/training_results_3s/audits/timee_loo_fusion/20261221T193721_67f2d743/products/report/all/<代次>/`。
看该目录的 `progress.log`。入口先保存身份和方案，再按全日同步留出重估，
最后回读四频冻结摘要才读测试。每块原始成员只解压一次，派生缓存和本地编译库在
`experiment_archive.scratch`。24 个并行任务建议预留 300 GiB 可用内存。
中断时在同一实现 SHA 给命令追加 `--resume <代次>`，核验既有断点后补齐，
有科学验收记录则只补归档。已有回执的代次不再计算。新报告经人工审阅后使用
`--resume <代次> --link` 复验回执并关联索引，程序不暂存和提交。

`plan.json` 列出候选、诊断和统计轴。`coeff/` 保留全部切平面与证书，
`freeze.json` 按频率、留出日或 full、目标 S/E/B 和方案名索引。
权重列按每类 eligible 的三个全局编号排列。零联合系数时内部权重不可识别。
`oof/full/test` 开头的 NPZ 每份对应一个频率和抽样种子。
keys 是目标和方案，sums、road、cells、cross、direction、use、oracle 首两轴是日、方案。
road 对应 identity.json 的字符串道路序。cells 从 1 起按 plan 的 order_from_one 排列，
count 是同列分母，low 只含 C3 且 X<5。tails 按所有日期合并后取 90% 和 99% 分位。
cases 按方案号、日号、点号、收益、系数、实际调整、三权重、三支、Y、X、速度计数、
E、A、H、B、类、slot、日型记录。交叉和方向依次按正、零、负编码。
`opening.json`、`qc.json` 和独立回执分别记录测试屏障、科学核验和原件验收。

在已验收代次上可用 `python -B -m analysis.mstt_timee_loo_decoupled.fusion.tables <代次>`
核对回执、分组分母、嵌套解及守恒，再将报告第 2–9 节数表输出到标准输出。
第 1 节由研究者根据数表独立撰写。不要把输出直接覆盖到已有报告。
