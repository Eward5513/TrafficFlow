# Share96 四频训练与审计

批次 `mstt-rep-share96-v1`，分支 `exp/mstt-rep_learning`。
[入口](../../../MSTT/run_rep_learning_auto.sh)调用[控制器](../../../MSTT/run_rep_learning_auto.py)。
[批次配置](../../../MSTT/configs/temporal_mix_e_rep/share96.json)锁定 12 个历史 run ID、4 个分类包和计算阈值。
旧控制器、D80 报告、历史权重与训练数据均只读。

## 机器准备

使用本机已有 TrafficFlow Python 环境，需满足现有 MSTT、SciPy 线性指派、scikit-learn、PyTorch CUDA、
Linux flock、/proc、findmnt、git、nvidia-smi 和 Python 3.11 的要求。在已经配置好的登录环境从仓库根目录运行。
入口不修改 shell 配置。

- `TRAFFICFLOW_CODE_ROOT` 指向当前工作树，未设置时由入口取工作树根。运行期间不要切换提交、换解释器或修改实现和配置。
- `TRAFFICFLOW_TMP_ROOT` 为现有本机协调根。保留 `trafficflow/control/gpu_uuid_locks`。
  本批的 `trafficflow/control/mstt-rep-share96-v1/` 保存启动回执、注册、任务图、状态、尝试记录与控制器日志。
- `TRAFFICFLOW_CPU2_CANONICAL` 为已核实的 NFS 服务端与 CPU2 正式根的远端完整路径，格式为 `server:/export/path/to/root`。
  `TRAFFICFLOW_BULK_ROOT` 为已存在、可写且与正式根同一 CPU2 导出的 scratch，避开输入和正式结果子树。
  两者须由机器环境提供。控制器按 findmnt 的 SOURCE、TARGET、文件系统和相对路径复核实际远端位置。
- GPU4 上 `TRAFFICFLOW_OUTPUT_ROOT` 必须是挂载的 CPU2 正式根，输入也从该挂载的 `xuancheng26/training_data_3s/` 读取。
  控制器仅在本批进程内把 `TRAFFICFLOW_DATA_ROOT` 指向该根。其他主机保留本机配置的 DATA 和 OUTPUT，
  另以 `TRAFFICFLOW_CPU2_ROOT` 指定挂载的 CPU2 正式根，默认同 OUTPUT。大文件路径必须在工作树之外。
- `$TRAFFICFLOW_BULK_ROOT/trafficflow/tasks/<run_id>/` 是 task_runtime 暂存。
  `$TRAFFICFLOW_BULK_ROOT/trafficflow/audits/mstt-rep-share96-v1/` 存放 mapped、packages、
  runtime、evidence、logs 和独立的 reports 汇总目录。正式路径遵循
  `$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/datasets/<dataset_id>/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/<experiment_id>/seed_42/<run_id>/`。
  CPU2 保留相同相对路径。发布校验由 task_runtime 执行，归档另核全部文件内容。在 CPU2 原位发布只核验一次物理副本。

## 命令

正常流程只执行一次启动命令。父进程等待后台进程持有队列锁、登记批次并写出状态，然后打印 started、PID、批次号及日志路径。
关闭 SSH 后后台进程继续运行。已活跃时重复启动返回原状态。返回既有 complete 前先核对交付清单的 SHA-256，
再按清单重新读取所有文件和分片，校验分片及拼接后内容。缺片、改动或多余文件返回 report_input_failure 和退出码 5。
本版的任务图与旧版不同。首次登记前应先完成代码复审。已登记的旧图和代码身份继续冻结，
发生版本冲突时保留整个控制目录、原 run ID、回执及产物，待按原版本核验迁移。禁止删除控制目录解锁。

```bash
bash MSTT/run_rep_learning_auto.sh all
```

以下命令供查看、缩小首次授权范围或恢复时使用。示例卡号只表达筛选格式。

```bash
bash MSTT/run_rep_learning_auto.sh status
bash MSTT/run_rep_learning_auto.sh all --gpus 1,3,5
bash MSTT/run_rep_learning_auto.sh stop
bash MSTT/run_rep_learning_auto.sh resume
bash MSTT/run_rep_learning_auto.sh report
bash MSTT/run_rep_learning_auto.sh query --source 30min/C3 --split validation --seed 42 --window 17 --node 103
bash MSTT/run_rep_learning_auto.sh query --source 1h/Full --role best_by_loss --split test --seed 46 --road-id "$ROAD_ID"
bash MSTT/run_rep_learning_auto.sh query --source 2h/C1 --split train --seed 42 --window 0
```

`--source` 也可传真实 run ID。道路 ID 使用原字符串，node 和窗口序号从零开始。query 使用已交付清单，
返回所选来源的进度、路表行、窗口和分种子矩。status 只读本机状态，包括 branch、commit、阶段、等待原因、
活跃物理 UUID、逻辑任务、进程、最近心跳、epoch、分片、下次轮询、峰值和错误日志。
`$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt-rep-share96-v1/controller.log` 对应控制器，
各工作进程写 `logs/<频率>/<变体>/<阶段>/.../<token>.log`。时间戳为 Unix 秒。

stop 写 STOP 并等在途任务安全结束。训练可运行到当前训练任务结束。挂载不可用时仍先按本机进程组、
PID 起始时间、token 和租约核验在途任务。确认退出后释放本地槽位，远端回执记为 awaiting_receipt，待恢复后验收。
控制器异常退出后用 all 或 resume 接管。all 保留已耗尽重试的失败状态。仅显式 resume 在重新核实环境、
来源及回执后为可恢复失败开启新一轮尝试，重新计算相关下游依赖，保留累计失败数、逐次日志、run ID 和已通过分片。
只在取得单实例锁后重新发任务。report 只在空闲且任务均有终态时用已核验输入重建，禁止重绑、重训或启动 GPU。
已验收的完整报告保持原样，重建内容留在 CPU2 与原报告比对。

## 依赖和自动判断

[任务矩阵](./__init__.py)按 30min、1h、2h、day 独立生成。首次登记先持久化 32 个逻辑键、候选 run ID、全部依赖、角色、
切分、种子、干预清单和不适用的表。数据集为 `variable_<频率>_p5_p15`。每频流程如下。

1. prepare 按历史 Stage 2 transfer 清单核验输入、节点顺序、四状态、日历、图、split、scaler 和采样日程。
   只读映射共享窗口，记录完整验证和测试索引及每切分 128 个固定 probe，seed 42–46 各 26、26、26、25、25 个。
   对齐旧清单，缺失或不一致时按固定散列和分层规则重建并记录差异。
2. prepare 解锁 C0、A48、A56 和 E、Adaptive0 历史校验。package 依赖 prepare，按历史 SHA 校验本批已安装副本、
   同频 D96 快照、原输入包或 D80 已交付快照。分类为 30min raw K5、1h raw K4、2h/day row_l2 K4。
   package 解锁全训练 D96 历史校验及新 ST、Full。历史清单使用 inventory 内容 digest，新增归档使用回执文件的 SHA-256。
3. C0 根据 seed42 每个训练目标窗口的末步真值流入均值选前 422 条路，按 node_index 打破并列。
   剩余按均流顺序连续分成 3 组各 328 条。共享组按成员元组排序，独立槽按节点顺序。
   C1 依赖 C0 映射和 E。E 使用第 100 轮 last，历史已释放 last 时使用校验过的 best_by_inflow 并披露间接验证依赖。
   原始 384 维在种子 42–61 上做 K-means++ 和容量受限 Lloyd，精确指派 984 个位置，
   100 次以内分配不变才接受，按最小 SSE、规范标签、种子排序。全部失败即阻断该项。
4. C1 归档解锁第 10、30、60、90、100 轮训练侧 A 反传，按日拆分。每个共同参照单独将 984 路指向同一模板。
   先同窗 384 维归一化，再按日期、轮次、参照逐级等权。每个维度至少 2 个不同支持，零范数阈值 1e-12。
   128 行分块积累边，保存支持、负率、标准差、四时段和反向标志。不支持的边无权，无边道路锁定。
   C2 只读 A 的目标图，从 C1 最大化类内无序边和。每次交换最大正增益超过 1e-10 的一对，数值并列按节点序，
   每 20 步与终止时重算，循环、无有效方向或达到 10000 步上限时报错。
   directions 和 graph 按侧及损失分别登记，方向再分轮次。仅 A/objective 主图参与 C2 锁定。
   inflow 是流入梯度诊断，失败会缺相应证据，独立于权重角色 best_by_loss 和 C2、C3 的提名。
5. C2 锁定后并行解锁 C2 训练、B 构图和 C3 初筛。C3 在 E 上逐路替换全部 4218 个条件，原成员采用留一均值。
   每组取代价最高 32 条共享路和代价最低 32 条独立路，等量均流匹配对照仅复测。完整 A 上按正收益降序选不重复路对，
   在 0、1、2、4、8、16、32、64、全部的有效前缀中重算联合均值模板，以全网 MAE 选最小，1e-10 内取较短前缀。
   C2、C3 在 B 上与各自直接上游比较冲突、匹配置换和 E 联合替换。B 不回选。
   C2 锁定后计算原 984 路的 B 图。C3 锁定后另对 C2、C3 共享名单并集计算 B_union，
   固定同一 C1 模型、五轮、窗口和三张共同模板。各自按完整 984 路计算类内边，另列保留者之间、
   进出者与保留者之间、进出者内部以及所有涉及进出者的边。保留者的类内边必须相同。
   review 按损失依赖各自的图，replacement 只依赖相应锁定映射及 E，全网 1406 路独立验收。
6. E 的 A 侧辅助门干预产生响应特征。C3 锁定、响应、Adaptive0、分类包和 E 就绪后离线比较原 ST、NID、
   交互残差及其行归一化、恢复响应、代价精确指派、20 次均流档内置换。offline_graph 按损失等待 B 图，
   E 的 joint 独立执行。A48、A56 的第 100 轮另做同容量离线聚类与跨频 ARI。A56_hour_mean 沿 48 格平均。
   A56_hour_residual 等待四频 prepare 和本频归档，只保留每频至少 2 个训练日期支持的 (r,q) 格，
   每个位置至少有 2 个共同小时格，逐路逐位置去掉这些小时的均值后展开。无可用格记 NA。
   共同掩码和逐频日期数见 residual/support.npz。离线结果不会增加训练任务。
7. 每个新变体独立经过 bind、train（含正式双角色评价）、publish、archive。仅 C 系列同频、完整结构和训练设置一致、
   规范槽向量逐项相同才引用最早真实来源。别名逐项等待来源对应回执，失败、相似或缺失不会触发复用。
   E、原 D96 历史校验通过及各真实归档完成后，立即并行安排主辅角色静态审计、验证和测试预测分析、重放。
   每个角色、切分、采样种子的干预只依赖同一份重放。新共享表模型在五轮上按 A、B 分开诊断，
   每轮另有真实更新 VJP。原 D96 只在主角色做独立诊断。C2 的 match 只读取 C1、C2 锁定映射、
   训练均流与 C1 五份 A 侧诊断，不向分组、训练或选优提供输入。
   其他频率可继续推进。全部可达任务收敛后自动核验、汇总和交付。

## 模型、指标和证据

训练继承 [Temporal Mix E](../../../MSTT/configs/time_decomposition/tod_jointhour.json)，显式保存验证和测试预测。
模型和训练采样种子均为 42，schedule_seed 跟随数据。全训练日期跑 100 轮，AdamW、lr 0.001、wd 0.0001、
5 轮 warmup 及 cosine，batch 16/32，clip 5，三项 dropout 0.1，关闭 AMP 与 TF32，四级监控。
保留投影后四状态、raw 权重 0.5、一致性权重 0。按五采样验证流入 MAE 等权和 objective 分别选优，沿用原同分规则。
同轮时逐张量核对权重后复用预测，逻辑角色均保留。

|组|有效输入|模型参数|
|---|---|---:|
|C0–C3|Value32、NID16、TOD8、JointHour8、425 槽 Adaptive32|322760|
|A48|Value32、TOD8、JointHour8、Adaptive48|946920|
|A56|Value32、TOD8、逐历史步查询的联合 Adaptive56|45488616|
|ST|D96，ST24 等权双中心化，保留 PE8|164264 或 165416|
|Full|ST 另加 NID、TOD、PE 去均值和 JointHour 同小时跨日型去均值|164264 或 165416|

A 组按新 E 随机初值复制 NID 及适用的 JointHour，保留原通道顺序与前 64 维一次 dropout。
独立时间片仅 A56 为 [48,56)，其他为 [48,64)。训练时保存初值、首个真实更新、五轮末状态和各指定轮首批使用梯度。
训练 probe 按官方日型分层，日期排序交替分 A/B，每日按 00–06、06–10、10–16、16–24 各选一窗。
初筛 A 每日型时段至多一窗。B 只检验稳定性，模型训练见过 B。干预改变原参数，之后执行相应中心化。完整网格 ANOVA
核对重构和能量，A56 按位置分块，非乘积命中权重另列。

[分量定义](components.py)将物理轴 position、road、hour 与分量显示顺序分开。
注册前逐变体枚举适用条件并核对移除键，包含 road_position、A48 的 node16 和 tail32 各自的递归移除、
A56 的 road_position_hour，以及 ST 的 interaction。分解和干预共用该映射。能量大小不能证明预测依赖。
回放按 seed 对账，保留原始批次及尾批。每个条件有独立回执与可加误差矩。
单项失败后仅在表参数恢复核验通过时继续，最终再验基准。interventions.json 按条件列出可用及缺少的种子与窗口数。
五份齐全并核定 128 窗才计算 pooled、等权均值和样本标准差，部分通过时只列可用种子的明细。
全部 160 组逻辑干预均须逐条件通过，等价映射引用已核验物理来源。

表使用梯度按实际命中聚合，在有效表和原表分别核验，绝对与相对容差为 1e-6 和 1e-4。
同一窗口、同一表项先计方向，零和近零不进方向分母，无支持记 NA。每类抽取至多两条高冲突路和低冲突半区均流近邻。
VJP 保持全网分母和空间传播，重置真实 dropout，替换对应原表块的 AdamW 实际更新。ST 中心化会传播到其他类。
历史实际步更新记 NA。重放使用归档批次边界与原尾批，逐元素限值为 1e-4 + 1e-5 × |存档值|，MAE 容差 1e-4。
异常时保留位置和数值并用正式评价路径再查一次。
road_delta 表示单路误差变化，road_delta_over_nodes 除以 1406 后与 vjp_dot_delta 的全网分母一致。
regroup_fixed_gradients 仅对真实模板上取得的固定梯度重分组。跨模板复核优先看共同参照图。

### C2 换组关联与 C3 名额复核

[配对规则](matching.py)先用最大重叠对齐三组标签。C1 的 A 侧 objective 按整条 384 维使用梯度，
以有效窗口和轮次中 cos_other 为负的比例打分。共享道路在五轮均有方向且总计至少有两个日期支持才入选。
按分数及节点序升序排列，取尾部四分之一和首部一半。高分从末尾开始配对，要求分数严格较高，
只在相同迁移状态内找对照，依次优先原模板相同、均流差最小、节点序最小，低分对照不可重复。
matches.json 固定分层、阈值、配对和未配对道路。gradient_support.csv 记录本次汇总可用的轮次和日期。

- migration_pairs.csv 和 migration_support.csv 分开列出实际换组和留组。主角色验证集按五采样等权，
  逐路收益为投影后流入 MAE(C1) 减 MAE(C2)，配对内相对收益为高分减低分。
  B 的变化用固定共同参照下类内有效边的负余弦频率均值之差。另列逐路有效边及下降量。
  matched.csv 仍是所有可用 A、B 诊断的描述性对照，class_conflicts.csv 列重训后本组梯度。
- 每频每种迁移状态至少两对，全部配对两侧均有 B 边支持且 C2 有自身重训验证结果，才计入四频判断。
  四频齐全时报告相对收益正向频数和最差频率。仅在真实换组层四频的 B 负率、重训验证 MAE 均下降，
  且高分相对收益均为正时列作支持。证据不足与方向不一致分开。全网联合重训仍会影响关联，
  五次观测采样共享模型权重，不能据此判断训练随机种子稳定性。
- direction_cohorts.csv 分开列完整名单与各类边的支持、缺失及负率。C3 进出成员的无支持道路单列，
  只看保留者无法判断换名额效果。E 联合换表、C3 相对 C2 实际来源的重训 MAE 与方向复核独立报告。

每个切分的 moments.npz 维度依次为采样、组、状态、统计量。最后一轴为绝对误差和、平方误差和、有符号误差和、
真值绝对值和、计数。sensitivity.npz 先核对同窗同路同标签，再计算平均预测绝对及有符号偏差、10 对差的绝对值均值、
总体方差和 MSE。按观测数切片单独统计。正式比较先等权五采样再等权四频。G 分母绝对值不大于 1e-8 记 NA。
压缩相对 E 主角色验证退化四频均值不超过 0.01 且各频不超过 0.02 才标记工程复核候选。

## 调度、恢复和交付

[调度器](scheduler.py) 的 `MAX_PHYSICAL_GPUS = 6` 覆盖所有在途、待起、接管的训练及 CUDA 审计。
未设置的掩码不限制。CUDA_VISIBLE_DEVICES、AUTHORIZED_GPUS、NVIDIA_VISIBLE_DEVICES、SLURM_JOB_GPUS、
SLURM_STEP_GPUS 和可选 --gpus 取交集。首次冻结前连续核对两次物理清单，每次交叉检查数量、
索引、UUID 和可见的驱动目录。查询不完整、清单不一致或已登记设备暂缺时退避重查。
非法掩码、完整清单上的无效选择和空交集阻断。授权上界按 UUID 冻结，恢复只可缩小。
每 15 秒探测全部授权卡，要求无计算进程、空闲显存至少 18000 MiB（A56 为 23000 MiB）且共享锁可用。
锁内复查，worker 继承文件描述符，仅见指定 UUID 为 cuda:0。CPU 进程屏蔽 CUDA。
无空卡无限等待，临时探测或挂载缺失单独重查。锁归属不明暂停派发。不得清空锁目录。

CPU 上限按 affinity、cgroup 和 112 线程预算取小并留余量。训练、CPU 重任务至多各 8 线程，GPU 审计至多 4，
CPU 任务最多 6 个。每在途进程预留 12 GiB，系统保留 16 GiB，I/O full avg10 超过 10 时限制新增并发。
容量预估按普通 run 28×8 GiB、A56 4×18 GiB 分别预算暂存、正式发布和异地备份，另加映射估算、
180 GiB 诊断与汇总及 20 GiB 余量。实际余量和参数峰值仍需在执行时确认。

23000 MiB 是 A56 的派发门槛。实际峰值和吞吐需在运行时检查。A56_observed.csv 记录监控抽样步
更新前后的分配量、该步开始及更新后的进程累计峰值和主机计时吞吐。保留全程峰值计数器，
没有刷新累计峰值时不能从该数值反推出独立单步峰值。

临时任务错误每轮按 60、180 秒退避，至多三次实际尝试。短时挂载缺失和探卡等待单独重查。
E 换表 OOM 时先减小并行条件数，单条件仍不足时再将独立窗口分块逐次减半，最小 1 窗。
基准和换表采用相同复制数、分块及尾批，按原始窗口计数汇总。联合替换在相同分块上比较全部候选。
正式训练和评价批量、精度、窗口不变。恢复按 assess_run 复用同一 last 或仅补收尾，已发布只补归档或审计。
训练、评价、发布和 CPU2 归档分别计数。末轮已提交且训练历史连续时，即使最终评价失败也保留训练完成证据。
只有完整通过正式合同的 run 才能发布。归档完整后才计入已验收复用，角色或切分审计失败只阻断相应后续分片。
坏哈希、身份冲突、标签错位、数值不闭合、无有效解、回放重复失败会标记失败或阻断对应依赖。
控制根或挂载身份错误会阻断批次。控制器终态码为 complete 0、stopped 2、partial 3、blocked 4、report_input_failure 5。
启动返回 0 仅表示登记成功或已找到队列。

工作树仅更新实验索引和报告，报告目录为 `analysis/mstt_temporal_mix_e_rep_audit/report/mstt-rep-share96-v1/`。
CPU2 的 REPORT.md、summary.json、coverage.json、QC.json、manifest.json、sources.json、mappings.json、
aliases.json、plan.json、jobs.json、acceptance.json、资源与租约清单以及 tables/index.json 对应逐项证据。
tables/details 按频率、来源、阶段组织，tables/roads 按频率组织。tables/interventions 按频率、来源、
角色、切分、条件给出误差矩和变化。失败回执和已验收子分片保存在 failed。原始训练权重、数据和临时构图向量留在 CPU2。
交付盘空间不足或 SHA 不符会失败。delivery.json 直接列出所有文件的字节数和 SHA-256，历史分片按清单读取。
程序不自动提交或推送。仅另行明确授权的批次可按仓库规范交付原件。
