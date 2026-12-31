# MSTT

## GPU4 宣城 5%–15% 同片补全与高低流量先验

`MSTT/configs/split_prior.json` 和 `python -B -u -m MSTT.split_prior` 只服务于
`exp/mstt-functional-routing` 的 `sp4d30a`。以主分支
`aab8cced1931889ec4aaab5db32c68bb399da614` 为只读参照，沿用
`g1f5d27a/v1_2341ba4514efb24b` 中 30min、1h、2h、day 的 m42/s42
四组 T/H/L/R。父批代码与修复记录、主副轮及回执随计划固定。移植范围包括同片数据校验、
TimeE 先验缓冲区、训练恢复证据、主轮严格加载、验证标定和双路公式。目标分支已有的
Value32 截断、注意力、时间表、投影、训练器和 GPU4 归档接口继续使用。
父批缺少的 functional_routing、road_class_ffn_fusion 在本架构均关闭。

先重放 16 个冻结主轮并校验验证输出。只从头训练 RH 和 RL，各 100 轮，
在全网前向中屏蔽末片动态输入，在对应 703 路上监督投影前后四态并选轮。
全部训练、复核、终评和联合推理共用一个派发账本，物理卡上限始终为四，一卡一项。
按频率合并 e42–46 拟合，A/B 共用 R，C/D 逐路拼接 RH、RL。A/C 全网标定，
B/D 按半区标定。先用 T 拟合再对共享 P 修正。验证与封存原件回读合格后，
整批唯一的 opening.json 开放原生终评和测试。测试联合推理先落无标签日块，随后关联真值。

在 GPU4 的 TrafficFlow 环境核对 CPU2 挂载来源、读写权限、容量和当前工作树后执行。
保留原 TRAFFICFLOW_TMP_ROOT，物理 UUID 锁仍由 task_runtime 解析。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=sp4d30a
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
export TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_CPU2_OUTPUT_ROOT"
W="$TRAFFICFLOW_OUTPUT_ROOT/.trafficflow-scratch/gpu4/tasks/$TRAFFICFLOW_BATCH_ID"
test "$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o FSTYPE)" = nfs4 || exit 1
mkdir -p "$W/cache" "$W/journal"
export TMPDIR="$W/cache" TMP="$W/cache" TEMP="$W/cache" PYTHONDONTWRITEBYTECODE=1
nohup setsid python -B -u -m MSTT.split_prior run > "$W/journal/controller-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1 < /dev/null &
```

使用同一环境下的 `python -B -u -m MSTT.split_prior status` 查看心跳、在用卡和已验收任务。
接管前核对进程、尝试目录和物理锁。计划写入前重试用 `run`，写入后用 `resume` 替换启动命令的
`run`。审查并提交兼容修复后，应在首次恢复时设置
`export MSTT_REVIEWED_REPAIR="$(git rev-parse HEAD)"`。保留失败记录和已提交轮次。
恢复先核对存活 worker，按阶段收取已有产物，只补缺失的计算或交付。开测后沿用已封存工件。

训练快照和运行记录位于 CPU2 输出根下的 `.trafficflow-snapshots/sp4d30a/<代次>/`。
联合原件位于 `xuancheng26/training_results_3s/audits/mstt_split_prior/sp4d30a/products/report/all/`。
控制器写入 `journal/delivery.json` 并退出后，复核
`analysis/mstt_split_prior/report/sp4d30a/<代次>/REPORT.md`，只编辑解读，保留自动生成的全部表格。
在相同启动环境下执行 `python -B -u -m MSTT.split_prior review`。该步骤从已验收的原件
重建原稿并核对表格，固定复核稿，关联 16 条复用、8 条就绪、8 条发布和 4 条联合记录。
只将报告与本批 36 条索引新增行单独提交，再前台执行
`python -B -u -m MSTT.split_prior close "$(git rev-parse HEAD)"`。
收尾会复核提交、归档控制记录并回收已核验的本批训练副本和缓存，保留 journal 和 closed.json。
交付阶段中断时，提交前补做 `review`，提交后补做同一提交的 `close`。不再运行训练控制器。

## GPU4 的 Chicago 末片重建与 I2I 对照

独立批次 `chicago_1000_p5_p15_i2i_gpu4_20261229` 仅在本分支的 GPU4 工作树运行。
核实 CPU2 的 NFS 导出源与正式输出根相符后，在同一启动环境中设置以下变量。
保留本机临时根、设备授权和现有物理 UUID 锁。首次启动和恢复使用同一批次。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=chicago_1000_p5_p15_i2i_gpu4_20261229
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
export TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_CPU2_OUTPUT_ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -u -m MSTT.shrp2.i2i run
# 仅在控制器退出后恢复
python -B -u -m MSTT.shrp2.i2i resume
```

使用 chicago_1000_v1/g01 的 p5_p15。按 30min、1h、2h、day 编号，每频依次为
TimeE-6 AllSpC2All、STAEformer I2I、STID I2I。保留 TimeE 全局分块、重算、守恒和完整监控。
GPU4 上的 TimeE 另启用可扩展显存段和三个残差分支的激活重算，保留整批 16 窗。
真实首批核对 RMSNorm 与 Dropout 的前向和反向重算摘要及随机状态。执行策略随准入证据保存。
基线通过 read_scene 只取流入，附加 TOD 和常量星期后分别投影 3 列和 36 列，均输出一列。
STAEformer 保持全局键值与原始缩放，查询块 1024，两个微批 3 累积为 6。
三种方案各按五采样验证流入 MAE 均值最小的最早轮选主权重。通过回载复核后逐项开放测试。

本机 control 下批次目录只放控制器锁和心跳。CPU2 上 task_runtime.tasks_root() 下的批次目录
保存场景缓存、execution/plan.json、state.json、events.jsonl、admission.jsonl 与各次尝试的
worker.log、heartbeat.json、phases.jsonl、peak.json 和退出记录。设备按可见物理 UUID 调度，
全程最多四张。空卡优先，共卡只用本批同型号同形状的空卡峰值。STAEformer 至少完成两轮
训练、五采样验证和保存后可采用其峰值，回载在 CPU 读权重，最终评分与每轮验证使用同一无梯度
前向和微批，额外逐点输出移至 CPU。TimeE 要求覆盖完整监控和测试。退让退出码 75。
恢复先核对启动时钟、进程、锁、尝试和原位发布回执。各运行的 last_checkpoint.pt
保留训练随机流、样本顺序、耐心、历史和主副最优。每项发布后在同一实验的
`audit/last_slot_validation/<批次>/g01/` 复算。联合配对在
`shrp2/audits/last_slot_reconstruction/<批次>/products/report/all/g01/`，
最终核对 execution/accepted.json、实验索引和 `analysis/shrp2/<批次>/report.md`。

## GPU2 的 SHRP2 Chicago 末片重建

独立入口 `python -B -u -m MSTT.shrp2 run` 仅用于本分支的
`TRAFFICFLOW_BATCH_ID=chicago_1000_p5_p15_last_20261229`。授权启动前核实 GPU2
的 CPU2 导出源、空闲卡和共享 UUID 锁。仅在该进程环境中将
`TRAFFICFLOW_CODE_ROOT` 设为当前工作树，`TRAFFICFLOW_DATA_ROOT` 设为已核实的
CPU2 正式挂载输出根，`TRAFFICFLOW_CPU2_MOUNT_SOURCE` 设为核实的导出源。
保留本机临时根。`CUDA_VISIBLE_DEVICES` 只填选定卡的完整 UUID，
`SHRP2_PHYSICAL_INDEX` 为对应物理序号。控制目录是临时根下的
`trafficflow/control/<批次>/`。plan.json 锁定八个身份，events.jsonl 记录派发和退出，
各次尝试另存日志、心跳和退出回执。核对进程、锁、已发布回执后，原环境改用
`python -B -u -m MSTT.shrp2 resume`。只恢复同一批和同一物理卡。

按 30min、day 顺序，每频依次训练 TimeE-6、TimeE-4、STAEformer、STID。
仅复用 Chicago g01 的 p5_p15，场景时钟为 0–199，保留未知星期。
逐场景通过 `read_scene` 对照原始格点与冻结 scaler，缓存已核对的重叠窗口公共片。
验证和测试各用五个车辆采样，测试在主轮严格回载并复核验证值后开放。
TimeE 继承 tod_jointhour 父配置和完整监控，隔离辅助门控的初始化随机数。
基线仅继承正式配置的结构和优化字段。六个交通通道后接 TOD 和常量星期占位。
STAEformer 按查询分块访问全路键值，保留原始头维的缩放和有效批 6。
STID 使用末片整数时间身份和 96 列展平投影，批量为 64。

训练写入独立临时任务，逐项通过 `task_runtime.publish_result` 发布至
`shrp2/training_results/datasets/`，由挂载原位核验。共同审计保存在
`shrp2/audits/last_slot_reconstruction/<批次>/products/report/all/g01/`。
清单和回执由 Chicago 结果根的 registry/experiment_delivery 管理。每阶段登记
实验索引，全部通过后审阅并单独本地提交本批 Markdown 和索引。

## GPU1 上的 TimeE 四分支融合

独立入口 `MSTT.run_timee_fusion4` 对 30min 的 T、历史先验 R、高低半专家做 A–D 续训和梯度审计。
见[训练目标、共卡调度、封存和交付](../analysis/mstt_timee_fusion4/README.md)。

三频补充实验使用独立入口 `MSTT.run_timee_fusion4_a`。1h、2h、day 各仅续训 A，
统一封存后离线复用 30min，比较追加训练与直接标定。见[操作与证据](../analysis/mstt_timee_fusion4/README.md#三频-a-扩展)。

## GPU4 上的 TimeE 和 High703 协同续训

独立入口 `MSTT.run_timee_high703_coop` 只接受 30min、p5_p15、五组各十轮。
同轮配对选模，五组统一封存，训练及审计最多占用三张物理卡。
见[来源、启动、恢复和交付](../analysis/mstt_timee_high703_coop/README.md)。

## GPU1 分流量完整专家与全参数微调

独立入口 `MSTT.run_timee_flow_specialists12` 统一调度四频 Low703、四频 High703-FT
和仅 30min 的四个完整分组专家。沿用原生 TimeE，十二项联合封存后开放测试。
见[批次规范、启动和交付](../analysis/mstt_timee_flow_specialists12/README.md)。


> 新正式任务沿用完整实验目录，训练写入 `training/seed_<model_seed>/<run_id>/`，单实验审计写入 `audit/<审计名>/<批次ID>/<代次ID>/`。下文旧布局及统计为历史记录，恢复按锁定的原路径。原件分别验收到 CPU2，每次结束更新本工作树索引。常规交付只含 Markdown 报告与索引，另行授权的审计原件例外见[归档与恢复说明](../analysis/EXPERIMENT_DELIVERY.md)。不自动推送。

MSTT is the project backbone: one temporal attention, one spatial attention,
and one SwiGLU. Finished experiments that are no longer trained from this
tree are recorded in [TRAINING_RESULTS.md](TRAINING_RESULTS.md).

`configs/default.json` is the program default used by the CLI when no other
config is passed. The current research parent and control is Temporal Mix E,
`configs/time_decomposition/tod_jointhour.json`. See [AGENTS.md](AGENTS.md).
Other layouts and schedulers are in
[IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md), which is not the
research baseline.

## GPU1 冻结 TimeE 的单、双、四专家

独立入口 `python -B -u -m MSTT.run_timee_frozen start` 读取
[十二项配置](configs/road_class_experts/timee_frozen.json)。
共享完整时空前缀，每路仅监督所属专家。每项先拟合 FFN 和完整头，再用主最佳冻结预测拟合标量门控。
[启动、恢复、校准和验收](../analysis/mstt_timee_frozen/README.md)。

## GPU1 四专家独立监督和分类器复训

[两阶段实验运行说明和字段字典](../analysis/mstt_timee_loo_decoupled/README.md)
对应 [12 项配置](configs/road_class_experts/timee_loo_decoupled.json) 和
`MSTT/run_timee_loo_decoupled.py`。批次为 `timee_road4_loo_decoupled_12_v1`。
每频率 S1 训练四个独立的 FFN 和完整预测头，S2 在正式 S1 主最佳上学习投影后权重，
R 在旧联合主最佳上重训投影前分类器。三种角色使用独立的 `monitoring/loo_v3` 验收。
S1 按三个候选各自的误差选模，归档中的单份预测仅作等权参考。
本批在 `architecture.parameter_counts` 和 `expert_initialization.json` 分列全模型、
冻结与可训练参数。S2/R 的 4,612 是可训练分类器的参数量。
正式收尾和中断补全都在验收前核对训练清单、元数据、逐种子预测和指标，
`sample_counts` 保留 train 5540、validation 1108、test 1385。预测归档仅覆盖后两项。
按频率分别复核三套路由对显著胜出点的利用、C3 共同低估和专家切换，建议在验证集锁定。

在 GPU1 的固定工作树根目录激活本机 TrafficFlow 环境后，保持前台会话运行。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
unset MSTT_AFR_DIRECT
python MSTT/run_timee_loo_decoupled.py start
```

只读查看用 `python MSTT/run_timee_loo_decoupled.py status`。
异常处理后续接原批次用 `python MSTT/run_timee_loo_decoupled.py resume`。
正常完成包含正式发布、CPU2 回执、验证冻结、测试回放、报告和本地审计提交。推送由用户处理。

## GPU1 上的 Temporal Mix E 道路 FFN 融合实验

`timee_road4_loo_ffn_softmix_v1` 使用独立配置
[`timee_loo_ffn_softmix.json`](configs/road_class_experts/timee_loo_ffn_softmix.json)。
母体为 `state_aux_gate_tod8_jointhour8_projected_all`。仅在下列四个数据集各训练一次
`AllSpC2All`、`p5_p15`，各自从头初始化并分配独立 run ID。

- `variable_30min_p5_p15`
- `variable_1h_p5_p15`
- `variable_2h_p5_p15`
- `variable_day_p5_p15`

沿用 E 的六通道输入、官方工作/休息日、TOD8 与 JointHour8、12 步末点重建、
全局空间注意力和四状态输出。训练采样与模型种子均为 42，schedule 沿用数据集。
100 epochs，训练/评估 batch 16/32，AdamW，学习率 0.001，权重衰减 0.0001，
5 epoch warmup 后 cosine，裁剪 5，三种 dropout 均为 0.1，AMP 关闭。
保留 mapped 窗口、分块评估和完整监控。验证和测试各用采样种子 42–46，
保留逐种子预测和指标、均值与样本标准差。按验证集物理尺度 inflow MAE 五种子均值
选择 `best_checkpoint.pt`，同次验证按原目标另选 `best_by_loss_checkpoint.pt`。
沿用同 epoch 复用和不同 epoch 分别评估、`by_loss/` 与比较记录规则。
测试只用于最终评价。后续仅与同频率、数据版本、划分、种子和指标均匹配的真实 E
结果比较，缺失时标注缺失，不补跑。

### 掩码和训练目标

共享 `road_inflow_decile4_v1` 按训练期全量 inflow 均值稳定升序，以
`k*N//10` 划分十分位。专家编号表示排除的类别，`allowed[n,e] = class_ids[n] != e`。
全网 1,406 条道路都参与注意力与监督，保留原零值处理。极低档与四通道全零集合不同。

| 类别 | 十分位 | 条数 | F0 | F1 | F2 | F3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 极低 | D1–D3 | 421 | 0 | 1 | 1 | 1 |
| 1 中低 | D4–D5 | 282 | 1 | 0 | 1 | 1 |
| 2 中高 | D6–D7 | 281 | 1 | 1 | 0 | 1 |
| 3 高 | D8–D10 | 422 | 1 | 1 | 1 | 0 |
| 有效道路数 | | 4,218 | 985 | 1,124 | 1,125 | 984 |

`road_class_ffn_fusion=loo_softmax_v1` 仅替换单层共享 T→S 后的 FFN。
四份 96→176→96 SwiGLU 从母体初始化值独立复制。每窗口每路按时间拼接
FFN 输入的 12×96 个值，经零初始化的共享线性层得到 4 个分数。
FP32 softmax 前将同号项置为负无穷，初始有效权重各 1/3，四状态共用。
各分支只算有效道路，共用一次残差 dropout 掩码，分别经过共享 RMSNorm 和 flatten 头。
按原节点索引同权累加归一化预测与末步特征，最后只做一次守恒投影。
专家权重和投影校正系数分开。原 AdamW 联合优化全部参数，只使用四状态物理尺度
`MAE(final_pred, y) + 0.5 * MAE(raw_pred, y)`。不增加路由或专家损失。
同号 FFN 对该类损失的直接梯度为零，共享模块仍接收全网梯度。
克隆后候选相同时路由器梯度可以为零。

`expert_initialization.json` 记录参数量、初始化摘要和掩码。
`monitoring/expert_routing.jsonl` 区分类规模、可见规模、`B*N` 次路由和
`3*B*T*N` 个 FFN token。固定训练、验证探针在 eval 模式下写入
`monitoring/ffn_capacity.jsonl` 和 `monitoring/mechanisms.jsonl`。
`road_softmix` 按类记录窗口道路对数量、平均权重、top-1 占比（并列平分）、
并列率、平均最大权重、熵（nat）及投影前 inflow 极差的均值（车辆数）。
禁止项为 null。集中或趋同只告警。容量统计仅覆盖各专家有效道路。
`expert_gradient_statistics.csv` 给出训练步路由器及四 FFN 的裁剪前后梯度范数。
第 1、5、20、50、100 个 epoch 的 `cross_class_expert_gradient_matrix.csv`
用固定训练探针的融合目标、全网分母和 `autograd.grad` 统计各类对各 FFN 的
直接梯度 L2，行是损失类别，列是排除类别。共享 head/value 无单专家专属表。

本配置默认启用记录版本 2。原监控继续保留，原矩阵只检查首个训练窗口的结构。
在 `monitoring/softmix_v2/` 下，`online/` 记录真实训练批次的路由充分统计、
裁剪前梯度和采样步参数变化，`snapshots/` 保存初始、首轮九个有效更新和
每轮末的完整模型。清单按 last 提交边界核对。诊断快照不参与恢复、选模或优化。
详见[审计流程和字段说明](../analysis/mstt_timee_loo_ffn_softmix/README.md)。

### 后续获准执行时的命令

在 GPU1 的本工作树仓库根目录、已激活的 `trafficflow` 环境中操作。
各终端均需指定本工作树为代码根目录。沿用本机配置的绝对路径
`TRAFFICFLOW_DATA_ROOT`、`TRAFFICFLOW_TMP_ROOT`、`TRAFFICFLOW_OUTPUT_ROOT`。
先核实实际挂载、读写权限、Linux cgroup、CUDA 驱动、`nvidia-smi`、`taskset`
和用户允许的 `CUDA_VISIBLE_DEVICES` 范围。不要设置 `MSTT_AFR_DIRECT=1`。
一次启动前台控制器，等待训练、发布、离线审计、CPU2 归档核对和审计产物本地提交全部结束。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
unset MSTT_AFR_DIRECT
python MSTT/run_timee_loo_ffn_softmix.py start
```

另一终端查询落盘状态用

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
python MSTT/run_timee_loo_ffn_softmix.py status
```

仅训练阶段中断时，在同一环境核实日志与原进程，再恢复原队列用

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
python MSTT/run_timee_loo_ffn_softmix.py resume
```

控制目录为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_road4_loo_ffn_softmix_v1/`。
`controller.lock` 防重复启动，`state.json` 记录配置摘要、数据身份、路径、等待原因、
频率、run ID、GPU UUID、CPU、命令、PID 和进程启动时刻。子进程日志追加到
`logs/<frequency>_<run_id>.log`。窗口复用既有 mapped 缓存。

控制器在占卡前核对四套窗口、日历、图、划分、scaler、schedule 和类别来源。
输入位于 `$TRAFFICFLOW_DATA_ROOT/xuancheng26/training_data_3s/`，需要
`shared/road_classes/road_inflow_decile4_v1.npz`、
`shared/inflow_statistics/daily_hourly_inflow_stats_v1.npz` 及各自的 manifest。
缺失或身份不符时停止，不自动生成。仅在另获数据生成授权后，按缺失项使用
`python -m MSTT.data.inflow_statistics` 和 `python -m MSTT.data.road_flow_classes`，
先核实已有文件，生成器会替换目标。来源包括 `shared/sequence_targets_12step/train/`
和序列清单、共享物理定义、划分与节点映射、四数据集节点映射及 `graph/r_graph.npz`。

每卡一项，按可见 UUID 申请仓库共享锁后复查空闲状态。训练子进程用逻辑
`cuda:0`。无合适资源时约每 15 秒轮询。初始显存预算 14 GiB 加 2 GiB 余量，
每进程主存预算 16 GiB，结果预算 11 GiB（含新增证据），另估 mapped 窗口和磁盘余量。
启动前按 manifest 样本数和实际设备区分已有与待建缓存、暂存、正式结果、日块、工作树、
Git 对象及 CPU2 归档。发布后在离线审计前复核。详见状态中的 `capacity_start` 和 `capacity_audit`。
这些是准入估计，须结合实际峰值、吞吐、剩余空间与失败日志核实。
根据 affinity、CPU 空闲量、cgroup 和并发分配线程，单进程至多 15。
不自动缩小 batch 或调整实验参数。

重启核对状态、来源、原命令和进程身份，接管仍在运行的子进程。
同时检查 `trafficflow/tasks/<run_id>/` 下的暂存结果与输出根下相同相对路径的
正式结果。沿用 `assess_run` 和 `task_runtime.publish_result`，有效 last 续训，
最后一轮已提交时只做收尾，已完成暂存只补发布。发布成功后核实正式目录。
进程身份不明、两侧冲突或无可信断点时保留现场并报错，失败后不自动循环重训。

### 发布后的 CPU2 留存

控制器在占卡前核对仓库已有 CPU2 NFS 源、设备号和权限。四项 published 后自动
按队列确切身份审计。先完成训练和验证分析、冻结建议，再执行预设测试比较。
审计在同批次核对三槽位重组与原输出，独立核对正式预测。训练面板的学习与等权 J 梯度
逐窗逐类配对。干预在每个采样种子内按点合并，再对有支持的种子等权。每频率的
`decision.json` 保存 12 个允许组合的证据和反例，测试只补充对照。真实 E 在本机
及经核实的 CPU2 正式根下按相同相对路径查找，缺失或冲突时仅做模型内部分析。
按每个 run 的原相对路径自动核对 CPU2 完整目录、文件集合、字节及 SHA-256。
同一规范目录原位核验，异地用 rsync 保留原件，冲突即停。日志另存 operations。
控制目录的 receipts/ 与 state.json 记录核验、报告路径和结果提交 SHA。
仅提交本次 report 批次，不 push。后处理失败保留阶段及路径，不自动重训。

## Layout

```text
MSTT/
├── train.py
├── evaluate.py
├── run_experiments.py
├── run_all_sp_c_state_aux_gate.sh
├── config.py
├── trainer.py
├── configs/default.json
├── configs/experiment_A_separate_value_mlp_projected.json
├── configs/all_sp_c_state_aux_gate_d128_projected_all.json
├── model/
│   ├── embedding.py
│   ├── adaptive_embedding.py
│   ├── attention.py
│   ├── transformer_block.py
│   ├── ffn.py
│   ├── head.py
│   ├── conservation.py
│   ├── auxiliary_gate.py
│   └── mstt.py
├── data/
└── utils/
```

`model/` does not open datasets or branch on task names. The graph is passed
in. A new spatial attention registers in `SPATIAL_ATTENTION`. A new traffic
input is added beside `InputEmbedding`, not inside `mstt.py`.

## Three paths

| Path | Config | Task |
| --- | --- | --- |
| Default single TSF | `configs/default.json` | `I2I` or `All2All` |
| Four value MLPs, shared TSF, projection | `configs/experiment_A_separate_value_mlp_projected.json` | `All2All` |
| Speed and count gate on those four MLPs | `configs/all_sp_c_state_aux_gate_d128_projected_all.json` | `AllSpC2All` |

The default copies the frozen run `single_tsf_adaptive128_100ep`, including
`ffn_hidden_dim=176`. Value is 32, road 16, TOD 8, DOW 8, then a 64-d
adaptive embedding. One T→S→FFN block uses global spatial attention, QK-Norm,
and temporal RoPE. The head is flatten.

The four-state control keeps that block and head. Each state has its own
`Linear(1, 8) → SiLU → Linear(8, 8)`. Conservation projection uses raw-loss
weight 0.5.

The gate uses the same four MLPs and the same block. Standardized
`average_speed_raw` and `speed_observation_count` only build

```text
g = 2 * sigmoid(Linear(32, 32)(SiLU(Linear(2, 32)(aux))))
```

`g` starts at 1 and multiplies the 32-d state embedding before the road,
TOD, and DOW tables. `configs/all_sp_c_state_aux_gate_independent_mlp_d128_projected_all.json`
keeps that multiplication and replaces only the auxiliary map: separate
`Linear(1, 8) → SiLU → Linear(8, 8)` MLPs for speed and count, concatenated
to 16, then one zero-initialized `Linear(16, 32)`. The same JSON is reused
for another frequency or penetration by passing that dataset id and its
observation key.
`bash MSTT/run_all_sp_c_state_aux_gate.sh GPU [GPU ...]` launches the four
`p10_p20` datasets.

## Data and selection

Train on sampling seed 42. Validation and test score seeds 42, 43, 44, 45,
and 46. The checkpoint is the lowest mean raw validation MAE. All2All and
AllSpC2All select on the mean validation inflow MAE. Test does not select
the checkpoint. Channel order is inflow, outflow, accumulation_start,
accumulation_end.

Windows live under
`training_data_3s/datasets/<dataset_id>/sampling_seeds/seed_<id>/flow/`.
The graph is `training_data_3s/graph/r_graph.npz`. Results go to
`training_results_3s/datasets/<dataset_id>/physical_<version>/MSTT/in_<input>__out_<target>/<observation_key>/<experiment_id>/training/seed_<model_seed>/<run_id>/`.
A new run gets its own `run_id`.

```bash
python MSTT/train.py --task I2I --penetration p05
python MSTT/train.py --config MSTT/configs/experiment_A_separate_value_mlp_projected.json \
  --task All2All --dataset-id variable_30min_p5_p15 --penetration p5_p15 --gpu 0
python MSTT/train.py --config MSTT/configs/all_sp_c_state_aux_gate_d128_projected_all.json \
  --task AllSpC2All --dataset-id variable_30min_p5_p15 --penetration p5_p15 --gpu 0
python MSTT/train.py --config MSTT/configs/all_sp_c_state_aux_gate_d128_projected_mixed_norm_e.json \
  --task AllSpC2All --dataset-id variable_30min_p5_p15 --penetration p5_p15 \
  --train-sampling-seed 43 --monitor-enabled true --gpu 0
python MSTT/evaluate.py --run-dir <run directory> --splits validation test
```

`--max-train-batches` and `--max-eval-batches` write a smoke run under a
`_smoke` segment. Do not point that at an official experiment directory.

The four-state All2All config sets `experiment_id` to
`separate_value_mlp_projected`. `--experiment-id` still overrides that name.
Finished and retired runs, including the four-TSF family and the shared-TSF
MLP head, are recorded in [TRAINING_RESULTS.md](TRAINING_RESULTS.md).
The adaptive widths 0, 8, and 16 on 5%–15% are in that file; their result
directories were removed from the data disk after the five-seed metrics were copied.

## RoadDowTod32

`adaptive_embedding_index_mode = road_dow_tod` (config `MSTT/configs/road_dow_tod/road_dow_tod32.json`) swaps the Adaptive32 road x relative-position table for a free road x week-slot table `[2016,N,32]`. `python MSTT/run_road_dow_tod32.py` trains the four frequencies, runs the audits in `analysis/mstt_road_dow_tod32/` and writes the Chinese report; see [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md) for the semantics.

## RoadTOD32 and independent NID32

`adaptive_embedding_index_mode = road_tod` (config `MSTT/configs/road_tod32/road_tod32.json`) is a free road x time-of-day table `[288,N,32]` shared across weekdays; `fixed_zero_tail_dim` (config `MSTT/configs/nid32_zero32/nid32_zero32.json`) gives Value32 | NID32 | zero 32 with no other identity. `python MSTT/run_road_tod32_nid32.py` launches the eight trainings (A and B x four frequencies) under a 50-CPU budget, dispatches the audits in `analysis/mstt_road_tod32_nid32/` after training and writes the Chinese report to `analysis/mstt_road_tod32_nid32/report/`; see [IMPLEMENTATION_REFERENCE.md](IMPLEMENTATION_REFERENCE.md).

## GPU4 自动学习样本分配

[实验说明与操作命令](../analysis/mstt_auto_functional_routing/README.md) 和
[GPU4 机器盘点](../analysis/mstt_auto_functional_routing/MACHINE_CONTEXT_GPU4.md)
对应独立入口 `MSTT.run_auto_functional_routing`。仅五个 AFR 配置启用
`direct_final` 和验证 RAM 缓存，默认训练路径继续暂存并发布。

[AFR v4 独立完整表征分类](../analysis/mstt_auto_functional_routing/oracle_learnability/full_representation/README.md)
使用独立入口和 `model/input_router.py`，从原始 12 步观测联合训练输入表征与分类头。
原专家和 v3 监督只读。正式执行、恢复、审计与单独提交结果的命令见该说明。

[AFR v5 完整时序路由与两阶段独立 TSF](../analysis/mstt_auto_functional_routing/oracle_learnability/temporal/README.md)
使用独立的 `model/temporal_router/`。冻结原 C/E 预测，比较时间平均、展开和可训练前缀副本。
启动、恢复与审计命令见该说明。

## AFR 双专家离线特征回归

[GPU4 第二阶段计划与命令](../analysis/mstt_auto_functional_routing/stage2/README.md) 使用专用任务
`AFRStack2I`，由独立控制器解析 `configs/afr_stack.json`。复用普通 MSTT 单变量回归与正式暂存发布，保留旧任务枚举和 AFR 直写限制。

## TimeE-High703

[独立高流量专家的运行、恢复、封存与交付](../analysis/mstt_timee_high703/README.md)使用
`MSTT.run_timee_high703` 和 `configs/timee_high703.json`。每频从头训练完整 TimeE。
1,406 路参加前向，仅 C2+C3 的 703 路直接监督和选模。四频验证封存后才开放测试。
原 E 和历史修正仅用于对照与离线审计。
