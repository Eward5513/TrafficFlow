# MSTT 四模型重建

正式入口为 `python -m MSTT.reconstruct`。默认配置 [reconstruction.json](configs/reconstruction.json)
只输出 `four` 为主终点。保留连续、有符号的物理四态，不取整、不截负、不加观测下界。
[Temporal Mix E](configs/time_decomposition/tod_jointhour.json) 是四角色的共同父配置和单模型对照。
[default.json](configs/default.json) 仍供原生单模型命令使用。

## GPU1 宣城主表补齐

[六行清单](configs/reconstruction_xuancheng_main6.json) 使用 `gpu1_stream_v1`。固定档为
`fixed_uniform/p10`、`fixed_uniform/p20`，频率记为 `fixed`，没有日程种子。波动档为
`variable_{30min,1h,2h,day}_p10_p30/p10_p30`。每行 m42，训练采样 s42–46，
每个条件独立训练 THLR 四个角色。训练每轮和封存后验证均遍历 e42–46。
唯一终点为 `four`。本批与下节双区间命令分别使用自己的完整配方。

核实当前 main、Python、挂载、配额和公共 UUID 锁。仅在该批环境中将输入、输出、
CPU2 归档根指向相同的已核验挂载，保留原 TMP 根和锁目录。每阶段启动前将
TMPDIR、TEMP、TMP 和编译与运行缓存放入对应的私有 runtime 目录，禁写字节码。
准备阶段用 `$B/$batch-prep/runtime`，控制器和恢复入口用 `$B/$batch/runtime`。
数据准备入口见[数据说明](../dataset/xuancheng26/README.md)。库存和容量检查后才可生产。
数据回执验收后，传入全部获准物理 UUID。首次入口只调用一次。

```bash
cfg=MSTT/configs/reconstruction_xuancheng_main6.json
python -B -u -m MSTT.reconstruct run --batch "$batch" --scratch-root "$B" --config "$cfg" --gpus "${gpus[@]}"
```

使用下节同一套 status、resume、score、deliver 和 retire 命令。禁止改配方、限制首轮卡数或
指定复用。每个完成的角色立即转存 CPU2，回读并释放本地副本后才记完成。计划、阶段和回执
由 `control/` 及 CPU2 `.trafficflow-snapshots/<batch>/<generation>/` 交叉核对。
终评和联合原件直接写 CPU2。最终核验及单独的报告与索引提交后，从无写入者的独立终端退场。

新包的 `Method.predict` 及独立 predict、score-file 的输入额外要求 `kind`、`setting`、
`observation_key` 和 `frequency` 与包一致。原始单键包沿用原字段，兼容读者仅允许
已核对的两个 bundle.py 文件版本，其余推理依赖的摘要必须保持一致。独立预测始终需要对应开放记录。

### 六行实现的循环静态审查

下表为代码路径和运行时验收条件。实际通过情况以本批 CPU2 回执、索引和最终报告为准。

| 项 | 预期及场景 | 调用路径、处理和证据 |
|---|---|---|
| A | 6 行、30 条件、120 新训、0 复用 | reconstruct.run → protocol.build_plan → main6.build 和 matrix。双配置校验和、枚举、反解析及代码清单写入 plan，恢复核对来源和挂载。老入口单独检验 8 行。 |
| B | 同日固定两档与波动同键四频独立，部分文件可续建 | main6_inputs → 车辆、独立四态、prepare_all_sp_c → checked 和 integrity。逐日比对来源、嵌套前缀、快照和窗口，冲突保留现场。五采样共用本档训练期拟合值。 |
| C | s≠42、e=42 或 e≠s 均读正确文件 | data.parent、_inspect_inputs、compare_inputs → roles.configuration → mapped_windows。数据摘要和观测差异按设置核验。训练独读一个 s，验证复用同档 e。开测前测试仅有字节摘要。 |
| C | H/L 责任分母、R 末片隔离、相同或不同主副轮 | trainer、roles.history、panels.verify_isolation、metrics.replay_selection、transfer.verify_all。验收初始化、梯度、排列、703 或 1,406 路、五采样逐项差及同轮权重。 |
| D | 预测无标签，p10 与 p20 不串读 | bundle、panels、standalone 同时绑定方法包、设置、采样、道路和日槽。先验收预测清单再由评分器关联真值。 |
| D | 6×5×5 与 14×5×5 | report.collect → main6_report.gate、historical、combine。先落本批统计，再按索引和历史回执逐文件复核。合表单列，跨频先在同 s 内平均。 |
| E | 锁忙、外部进程变化、同档共享缓存、空间骤降 | scheduler.Queue.stream → devices.scan、watch → storage.rolling。锁忙撤销预留，风险退让保留断点。读租约和构建锁阻止回收在用映射。 |
| E | 首轮中断、已提交缺 last、监控表中断 | checkpoints.resume_checkpoint 区分零提交和丢失断点，后者停止。校验赢家、优化器、调度器及 RNG。transfer.interrupted_lags 仅接收匹配本次中断的临时表。 |
| E | 复制中断、远端已验未删、已删未记、空挂载点 | pending → handoff → resolve。设备或来源变化即停。按远端及本地双清单续传，已验残留只按 inode 和摘要删除，角色迁出后只读 CPU2。 |
| F | 已验证未开测、已开测中断、终评未发布 | workflow.before_test 和 execute 核实全批 seal、validation、训练释放及 opening。已暴露后只恢复冻结状态。finish 只补缺失原生结果或发布。 |
| F | 归档完成而报告或索引中断，退场中断 | score 与 deliver 复核依赖，verify_complete 对账 120+30+30+120+30 个逻辑作业及 120 份发布。retire 核对提交、已验文件和持久记录。 |

首轮发现多档 scaler、日程假设、旧总数和合表键冲突。第二轮沿共享读取器和恢复入口复查，
改为完整车辆字符串匹配、逐键锁和带来源的只读旧批映射，并保留监控中断保护。
终轮按上表复审身份、依赖、冻结边界和回收顺序。外部突发显存分配、NFS 故障及实际吞吐
仍需在正式作业中监控。

运行中发现控制器的空间统计可与同进程的角色转存重叠。目录遍历时短暂打开的
文件描述符也会触发读者保护。现用进程内可重入锁协调本地空间遍历、读者复查和
最后的删除操作。逐文件摘要、远端回读和复制仍可并行。所有进程的文件描述符和
映射检查、角色锁及缓存租约保持原有约束。发生拦截时保留待转存记录和原始目录，
待控制器及工作进程退出后依本批 `resume` 重验和补传。报告分列受影响运行的
训练派发次数和包含等待的释放时长。

## GPU1 双区间五训练采样

[reconstruction_train5.json](configs/reconstruction_train5.json) 单独启用
`gpu1_stream_v1`。以下为授权运行的入口。B 是已核实的 GPU1 专用本地挂载目录下的
`trafficflow-main_exp`，batch 是未使用的短标识。先设置四个仓库根、CPU2 的 NFS
导出源和输出根。为启动进程创建私有 `$B/$batch/runtime`，将 TMPDIR、TEMP、TMP
与各类运行缓存指向该目录，关闭字节码写入，控制器日志写入同批目录。
共享的 TRAFFICFLOW_TMP_ROOT 保持原值。下文单区间示例和首批限制只适用于原策略。

```bash
python -B -u -m MSTT.reconstruct run --batch "$batch" --scratch-root "$B" \
  --config MSTT/configs/reconstruction_train5.json --gpus 0 1 2 3 4 5 6 7
python -B -m MSTT.reconstruct status --batch "$batch" --scratch-root "$B"
```

仅在控制器及继承锁的 worker 均已离开时用同批、同根和同授权设备 `resume`。
缺评分用 `score`，缺交付用 `deliver`，均指定同一 `--scratch-root`。经审查的基础设施修改
须先提交，再加 `--repair-from` 和计划中完整的原提交号。计划不动，另记 repairs。
预检器变更只允许首次派发前建立衔接。若原科学依赖或封存推理发生变化，停止接续，
保留既有暴露记录与原件。开测后不再标定。自动交付只写报告和索引。
人工审阅交付提交后，在独立终端从同一环境执行
`python -B -m MSTT.reconstruct retire --batch "$batch" --scratch-root "$B" --delivery-commit "$commit"`。
收尾进程的输出不能重定向到正在归档的目录。

每个 batch 只允许一个 generation。B 下的批次目录按 tasks、control、runtime、delivery
和 publish-status 隔离。GPU1 只保有活动角色与窗口。CPU2 输出根下
`.trafficflow-snapshots/<batch>/<generation>/` 保存 plan.json、training/<result_rel>、
receipts/<run>、repairs 和最终 controller。CPU2 上的 `.trafficflow-finalize/<batch>/<result_rel>`
承接终评，发布锁内原子改名至正式 result_rel。快照独立且只读。联合产物仍用下文规定的
seal、validation、test 三代次目录。transfers.json 对账两类回执和各阶段时刻。
generalization.json 保留各数据集的验证与测试 s×e 表、未舍入差值和明细。

### 双区间静态复核记录

下表记录调用路径与预期证据。实际通过情况以对应批次的原件与回执为准。

| 项 | 要求与处理 | 复核入口和证据 |
|---|---|---|
| A | p5_p15 与 p5_p35 同频同 s 分开，固定 m42，四频各五个 s，THLR 全新训 | protocol.build_plan、matrix 将 160 个显式 result_rel 反解析，plan.json 绑定路径、配置、身份与源码 |
| A | s≠42 的训练数据和 SX 来自 s，验证和测试 e 各遍历 42–46，scaler 固定 | data.prepare、compare_inputs 比车辆、日历、字节摘要、训练真值与抽样差异。data.json 分开记录 288 槽道路分组与 277 窗末片统计 |
| B | 首扫和恢复均用完整授权集合，单物理卡同一把锁，竞争退避 | Queue.stream、launch、worker、devices.watch 复查 UUID、inode、显存增长及预算。admission.jsonl、dispatch.json、workers 和 peaks 关联 PID、时刻、首个前向与实际峰值 |
| C | 只算 four。训练抽样和评估抽样波动分开，按同 s 聚合四频和八格 | metrics.score、report.collect 校验 T→P、P→Q、T→Q 的逐块分层贡献、日均值与去日结果。按同一划分的 200 格对账 |
| D | 角色各自更新。HL 在 raw 和 final 监督 703 路，R 截末片后补 Value32 | trainer.train_task、protocol.supervised、bundle.Method.isolate 检查参数、门控、时间表、样本排列、真实分母与干预。原生保留全网预测 |
| D | 首轮中断只恢复本批。已提交却缺 last 则保护现场。主副同轮核对权重，异轮都严格加载 | checkpoints.resume_checkpoint、recovery_record、roles.qualify 比对 owner、RNG、优化器、历史与 earliest winner，按提交边界恢复监控和 JSONL |
| D | 验证写完仍须核对全部来源和回放才可开测。开测后中断仅沿原封存恢复 | Controller.before_test 验收 160 条交接及 40 套包，复评逐 e，封存两份归档再写一次 opening.json。panels.evaluate 先落预测再按键读取 Y 和原生主轮 |
| D | 终评与发布分开，归档后缺报告和索引只补交付 | roles.native_evidence 和 assess_run 重新判断 finish。保留原生恢复证据，挂载发布不做 JSON 路径替换。delivery.verify_complete 对账真实回执、440 个作业和索引 |
| E | 锁内不遍历前序条件 | workflow.jobs 按阶段整体验证，check_dependency 按目标生成签名，verify_opening 绑定整批记录及当前包和回放字节 |
| F | 逐模型验收即释放，传输中断续传，远端已验或部分清理只补差额 | transfer.pending、handoff、resolve 核对完整清单与 SHA-256，重载主副及 last，写 accepted 和来源，再按文件身份释放并写 released，最后写 done。后续从 CPU2 读取 |
| F | 挂载异常停止危险操作，磁盘不足时优先回收空闲窗口，共享读者退出前不得删除 | workspace.check、storage.rolling、mapped_windows 按真实挂载和设备复查。space.json 记录预留、读者、剩余和峰值。缓存构建和回收同时受键锁及读者租约保护 |

第一轮核对旧入口、配置与路径，补齐区间键、显式路径、全卡策略和逐模型交接。
第二轮沿训练、断点与开测分支检查，补上主副验证、远端来源、终评凭据与配对复算。
第三轮从命令到交付重读，收紧中断缓存、未知文件和发布状态检查，分开控制归档与联合产物。
末轮按上表复核静态分支。运行时仍需跟查首批真实更新、首个远端回读及整条件释放。
外部显存突增、共享盘余量和 NFS 可用性取决于现场，退避和断点不能保证永无故障。

运行中复审发现，显存退避可能发生在监控表已写完、尚未原子更名时。交接遇到
`.moment_lags.csv.<随机后缀>` 先核对同一任务的退避、进程、写入时刻、完整字段、
逐行采样键与之前各轮的内容。仅将可归属的原文件作为故障证据随快照逐字节验收，
在 accepted.json 与 transfers.json 记录关联，仍用恢复后的正式表。其他未知文件继续隔离。
再次退避可能出现在恢复后的第一轮内。此时以同一尝试日志中的本批 last 路径、
恢复起点和首步为证据。若有本次尝试的完整轮次，还须从起点连续计数。
只允许未提交轮的监控数值存在差异，之前各轮逐字段相同，全部行键仍须一致。
两轮均按 A–F 复查，修复限于转存识别、报告和交付索引中的修复追踪。
保留计划与源版本，不更改训练、选轮、推理或开测条件。

## 运行示例

以下命令只供另行获得执行授权后使用。进入对应 Git 工作树，按根目录
[AGENTS.md](../AGENTS.md) 选择本机环境并设置代码根。需要已有的 NumPy、PyTorch、
Linux flock、nvidia-smi、Git 和已核验的 CPU2 文件系统。数据、结果和临时根来自本机配置。
下面的 0、1 是示例物理卡号，实际只填获准设备，也可填完整 UUID。批次名须唯一。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
python -m MSTT.reconstruct run --batch verify30 --frequency 30min --reuse MSTT/configs/reconstruction_history.json --gpus 0
python -m MSTT.reconstruct run --batch fresh30 --frequency 30min --gpus 0 1
python -m MSTT.reconstruct run --batch history4 --reuse MSTT/configs/reconstruction_history.json --gpus 0 1
python -m MSTT.reconstruct run --batch newL --frequency 1h --reuse MSTT/configs/reconstruction_history.json --train-roles L --gpus 0
python -m MSTT.reconstruct run --batch paired --reuse MSTT/configs/reconstruction_history.json --variants three four three_r2 four_r2 --gpus 0 1 --limit 2
python -m MSTT.reconstruct status --batch verify30
python -m MSTT.reconstruct resume --batch verify30 --gpus 0
python -m MSTT.reconstruct calibrate --batch verify30 --gpus 0
python -m MSTT.reconstruct score --batch verify30
python -m MSTT.reconstruct deliver --batch verify30
```

每条 run 是独立例子。其余命令按故障阶段选用。首次建议只跑 verify30，期望零训练、四次复用、
一套标定和一次联合终评。默认四频从头训练 16 个角色。指定 `--frequency` 只解析该频率。
`--config FILE` 可另给同字段 JSON，`frequencies × model_seeds × train_sampling_seeds`
构成条件矩阵。`observation_key` 与 `schedule_seed` 必须匹配已发布的数据包。
`validation_sampling_seeds` 和 `test_sampling_seeds` 是独立的非空无重复面板。
`resources` 的 CPU 核、主存 GiB、GPU 空闲 MiB 和并发 I/O 数约束派发。模型种子控制本角色
全局 RNG 和训练顺序，父版独立时间表生成器沿用 identity_init_seed。训练采样与 scaler 拟合采样分别记录。

## 输入与方法

使用 `xuancheng26/training_data_3s/datasets/variable_<freq>_<observation_key>/` 的
`independent_fcd_v1` 和共享划分、图、日历、目标 scaler。5 分钟统计，3 秒信号相位。
严格按原序 1,406 个字符串 edge_id。每个自然日 288 片，12 片窗口末片目标槽 11–287。
当前样本为训练 20 日、验证 4 日、测试 5 日。以 manifest 为准，不跨日。
任务 AllSpC2All 的 x_raw 为 [B,12,N,6]，依次为 inflow、outflow、accumulation_start、
accumulation_end、average_speed_raw、speed_observation_count。未观测速度按官方零填充并保留计数。
X 取末片前四通道。目标 y_raw 为 [B,1,N,4]。raw_pred 和 final_pred 是投影前后标准化输出，
分块里角色名表示反归一化 final，后缀 _raw 表示反归一化 raw。原生归档的 pred_raw 也是物理 final。

| 角色 | 动态输入 | 直接监督和选轮 | 历史来源 |
|---|---|---|---|
| T | 12 片 | 全网 | Temporal Mix E |
| H | 12 片 | C2+C3 | High703 从头训练 |
| L | 12 片 | C0+C1 | Low703 从头训练 |
| R | 前 11 片 | 全网 | 观测矫正 A，prior |

训练日完整 288 片的全量流入均值按原索引稳定排序。切点 kN//10，按 D1–3、4–5、6–7、8–10
合为 421、282、281、422 路。两半各 703，包含训练真零道路。程序从共享 sequence_targets_12step
生成训练统计和原序类表副本。已有统计或类表时核对一致性。只在工作树外的联合结果中保存重建表。

四套独立的 Value32、NID16、TOD8、JointHour8、Adaptive32 和单层共享 TSF。
JointHour 行为 arranged_rest × 24 + slot // 12，读取正式调休日历。R 在值 MLP 和辅助门控之前截断
六通道，之后补一片零 Value32，12 片身份不动。全路完成注意力、flatten 和动态守恒投影。
每个角色在责任路上优化四态 MAE(final) + 0.5 MAE(raw)，单位为辆。100 轮，批量 16/32，
AdamW 1e-3，衰减 1e-4，预热 5 轮后 cosine，裁梯度 5，三种 dropout 均为 0.1，无 AMP、TF32 或早停。
主轮取各验证采样流入 MAE 等权均值最小的最早轮，副轮按同次验证的目标函数选取。只用主轮融合。

1. 训练采样中每个目标只计一次。SY = ΣY_I，SX = ΣX_I，c = (SY−SX)/SY，p = 1−c。
2. 每半验证集分别求 α。以 |M_I−T_I| 为权重取 (Y_I−T_I)/(M_I−T_I) 的下中位数并裁至 [0,1]。
   零方向只计入目标，全零取 0。四态共用 P = T + α(M−T)。
3. 全验证集联合最小化 mean |T_I + a(R_I−T_I) + b(X_I−pR_I) − Y_I|。
   0≤a≤1，0≤b≤8a。λ=a，K=b/a。a=0 时 K 不可识别，增量直接取零。FP64 支持平面裁切，
   保存全局下界、可行上界、顶点、轨迹和原式回算，绝对间隙大于 1e−9 时拒绝封存。
4. 卡尔曼式观测修正对 I、O 分别算 δ_g=λ[R_g+K(X_g−pR_g)−P_g]，Δ=(δ_I+δ_O)/2。
   Q=(P_I+Δ,P_O+Δ,P_N0,P_N1)。没有递推。_single 以 δ_I 同步修正两流，供阶段对比。
5. `three` 和 `three_r2` 的低半 P=T。单独请求这两格可完全省去 L。
   仅带 `_r2` 时按 C0、C1 的验证 X_I=0 点拟合保留率。以 T 的单路修正 B 为共同参照，
   最小化 mean |Y_I−(1−γ)B|，取最小最优 γ，r=1−γ。无触发或全零方向取 r=1。
   只对低半 X_I=0 的 Q_I 乘一次 r。它可能引入守恒残差。四格高半必须相同。

## 复用、封存与恢复

[历史配置](configs/reconstruction_history.json) 按频率锁定 16 个来源的主权重 `sha256` 和 CPU2
回执 `receipt_sha256`。T、R 用 legacy，H、L 用 training。新角色以 timee_reconstruction_v1_ 加角色命名。
自定义来源也用 runs 或 template、experiment_id、layout 指定，两种摘要可选，提供时必须匹配。
`--train-roles` 明列重新训练的角色，其他角色必须通过 CPU2 原件清单、身份、数据、历史、选轮及严格加载。
旧测试文件只登记存在性。所有来源均重新推验证预测。历史 T/R 优先核对逐采样验证表，再查主轮训练历史。
无可核实明细时标为 `mean_only`，只复核主轮流入 MAE 和目标损失均值。已有明细残缺或互相矛盾时停止。
权重可复用不代表可续训。历史 run 不修改。详见[实现说明](IMPLEMENTATION_REFERENCE.md)。

控制目录为本机 `trafficflow/control/mstt_reconstruction/<batch>/`。同机器同批只允许一个控制器，
工作进程继承控制器和物理卡 UUID 锁，持有到退出。首批上限四卡，首次真正使用 GPU 的任务退出后
永久解除，同一批跨阶段共享，始终服从设备授权及硬上限。异常先隔离，排查后恢复。
status 可看 PID、启动 ticks、心跳、进度、退出记录、日志名及完成回执。日志在
`task_runtime.task_dir("reconstruct_"+batch)/logs`，最终随联合原件归档。控制器前台持续推进，
断连先查 status。已有活进程时拒绝重复控制。

- resume 按已锁定计划恢复。新训练在写历史和截断监控前核对最后提交轮、两组赢家、优化器、调度器及 RNG。
  首轮尚未提交时可以重启。已有提交证据却缺少 `last_checkpoint.pt` 时保留现场并停止。
  恢复会按已提交历史重建 JSONL 日志。训练结束先写 weights_ready，保留 last。
- calibrate 需要预先完成验证基础预测，之后自动回放和终评。开测前，常规和恢复流程都逐条件
  重核当前输入和角色来源、包文件、基础与回放分块、R 干预证明、标定输入与参数、验证分数和真值清单。
  整批验收归档后才写 opening.json。已开放批次禁止重新拟合或覆盖，改变科学条件须用新批次。
- 控制目录中的 `space.json` 按文件系统记录剩余用量估计和余量。默认四模型每道路窗的主要数组
  在验证阶段占 448 B，测试阶段占 304 B。另计索引、包、原生预测、训练与监控、缓存、发布和归档。
- score 需要已完成原生终评和测试预测，独立补评分与交付。deliver 只补已完成的原生发布、
  归档和报告索引。终评和 task_runtime 发布前均重验封存的初始化、配置、历史、最后轮和主副权重。
  保留源目录。CPU2 每个训练原件按原相对路径独立验收，并用下批复用流程复核。
- CPU2 联合根为 `xuancheng26/training_results_3s/audits/mstt_reconstruction/<batch>/products/report/all/`。
  同一代次有 _seal、_validation、_test 三个目录。每个条件的 _seal 子目录含 manifest.json、
  inputs.json、graph.npz、角色 .pt 及来源 .json。_validation 存 data.json、base、calibration.json、
  replay、verified.json。_test 存 opening.json、predictions 和 REPORT.md。两个面板均另存 targets、
  targets.json、scores.json、日块摘要、轴和来源。验证和测试回执各绑定完整真值清单。
  H/L 各自 703 路用于复核选轮，另列 1,406 路全网诊断。four 按全网统计。
  均值和样本标准差按采样汇总，跨频等权，模型种子分列。
  增益为参照误差减变体误差。只对请求的配对做分层及留日汇总。
- 工作树只写 `analysis/mstt_reconstruction/report/<batch>/<代次>_test/REPORT.md` 和实验索引。
  另按交付规则人工审读后单独提交。控制器不提交、不推送。

## 无标签部署和独立评分

令 BUNDLE 指向某一个 _seal 条件子目录或其 manifest.json，OPENING 指向同批 _test/opening.json。
在原目录加载可省略 --opening。复制部署需该条件的包、开放记录和与封存摘要一致的推理源码，
无需训练目录或 Git 元数据。加载、预测与独立评分核对 `inference_sha256`，缺少摘要的旧包无法通过。
CLI 独立命令使用 CPU。
输入为单日 NPZ。dataset_id、date（YYYY_MM_DD）、sampling_seed 是标量，edge_ids 与 channels
是字符串数组，target_slot 与 sample_index 是递增整型向量，x_raw 是上述物理 float32 观测。
评分文件保留相同六个身份字段，channels 改为四态顺序，Y 为 [B,N,4] 物理真值。输出使用工作树外新路径。
预测命令同时生成同目录下的 `$PRED.json` 摘要回执。移动预测文件时保留此回执，独立评分会核对两者。

```bash
python -m MSTT.reconstruct predict --bundle "$BUNDLE" --opening "$OPENING" --input "$OBS" --output "$PRED"
python -m MSTT.reconstruct score-file --bundle "$BUNDLE" --opening "$OPENING" --input "$PRED" --targets "$LABELS" --output "$SCORES"
```

```python
from MSTT.reconstruction.bundle import Method

method = Method.load(bundle_path, opening=opening_path)
states = method.predict(x_raw, date=date, target_slot=slots, edge_ids=edges,
                        channels=channels, dataset_id=dataset_id)
q = states["four"]
```

API 每次接收同一自然日的合法窗口，返回 X、各主模型、P、两路增量、同步 Q 及请求的终点。
仅三模型或仅 R2 包使用其声明的变体键。跨域输入会被拒绝。
