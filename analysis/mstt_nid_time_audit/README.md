# GPU4 独立 NID16 时间分类审计

审计第一阶段四张跨时间共享的道路表。在每个窗口复制一张可导表，分别研究局部下降方向、需要移动的幅度、
跨日复现和冻结修正效果。不训练、发布或改动任何模型。上一轮 Share96 释放本工作树后，由用户复审并单独授权运行。

## 启动与恢复

在 GPU4 的 `exp/mstt-rep_learning` 工作树根目录，使用本机 TrafficFlow 环境。

```bash
python -m analysis.mstt_nid_time_audit start
python -m analysis.mstt_nid_time_audit status
python -m analysis.mstt_nid_time_audit resume
python -m analysis.mstt_nid_time_audit report
```

- 正常只需一次 `start`。父进程等脱离终端的控制器持有队列锁，写入登记及状态回执，再返回 PID、
  批次 `gpu4-nid16-time-v1`、状态与日志位置。启动成功只代表已登记。重复启动返回当前状态，已交付时复查交付。
- `status` 读取本地状态，包括上轮版本约束、每频阶段、进程、GPU UUID、已完成日期和窗口、心跳、失败、
  重试与交付情况。心跳和日志用 Unix 秒。验证和测试进度的日期键为 `seed_日期`，同日期不同抽样分别计数。
  面板按每天实际选择的 5 窗计数，提取与回放按每天 277 窗计数。失败后 progress 显示最近一次尝试已写完的块和日期。
- `resume` 在原版本下复核后恢复。控制器或 SSH 意外退出时，存活的 worker 继续持有队列 FD 和相应 UUID 锁，
  直至进程结束。锁仍在使用时不重复派发。控制器退出且所有 worker 均退出后才可接管。禁止清锁或手改回执。
  版本、环境、来源和块身份冲突要先查明原因，不能跳过校验。临时错误按 60、180 秒重试，三次失败停止该频。
  复核期间 previous_progress 仅供参考。coverage 从完成清单和复核过的日期块重建，未完成阶段的日期只计进度。
  只有通过依赖、内容与来源校验的完整阶段可供后续使用。旧 PID、活跃任务和 GPU 占用均不继承。
- `report` 在空闲队列上同步校验并交付。已有交付仅复核，单独返回核验回执，保留原交付和状态。
  阶段不全时返回缺失阶段、进度和失败原因，保留旧状态，不派发计算。
  `complete` 要求四频全部成功及交付复读通过。`partial` 表示频率失败或冻结不全，`blocked` 表示控制或汇总受阻。
  失败时保留完整块和 CPU2 暂存证据。程序不执行 Git 写操作。验收后的结果另做本地提交。

控制器核对批次、HEAD 和登记摘要，按 token 合并本地尝试回执与 CPU2 启停事件。单独写出的启动请求
还需启动事件、worker 心跳或结果佐证。status 和交付的 jobs.json 按频率记录 stage_launches 各阶段累计启动数、
retries 同一阶段首次启动之后的累计重启数（含恢复和挂载重试）、attempts 本控制器当前阶段占用的尝试次数
（挂载错误退回次数）及 last_failure 最近一次失败。status 与 QC.json 的 run_history 分别记录批次峰值
peak_gpus 和本次控制器峰值 controller_peak_gpus。历史有缺口时列出 history_gaps，批次峰值和累计重试为 null，
stage_launches 仅表示有证据的启动次数。

### 环境与隔离

`TRAFFICFLOW_CODE_ROOT` 缺省取入口所在 checkout，与当前目录和 `data_root.py` 一致。保留本机
`TRAFFICFLOW_TMP_ROOT/trafficflow/control/gpu_uuid_locks`。本批小回执位于同级的批次目录。
核对同一 checkout 下 `mstt-rep-share96-v1` 的 settings、状态、心跳、队列锁及控制器进程。
该批仍活跃时禁止启动。已退出的终态包括 partial，前一批的通过与否不参与本批结论。

GPU4 的 `TRAFFICFLOW_OUTPUT_ROOT` 指向 CPU2 的正式根。仅本批进程把 DATA_ROOT 指向同一目录。
`TRAFFICFLOW_CPU2_CANONICAL` 是 `server:/export/path/to/root`，
`TRAFFICFLOW_BULK_ROOT` 是已存在的同一 CPU2 导出中的独立可写暂存根。未显式提供时，
从本机已校验摘要的 Share96 登记读取正式根与暂存根，逐项核对正式路径、锁根和真实 NFS 来源。
无法确认时阻断或进入 `waiting_for_mount`，每 15 秒重查，不回退本地盘。CPU2 仅提供存储。
日志、运行缓存、全量原件、临时分块和汇总均在
`$TRAFFICFLOW_BULK_ROOT/trafficflow/audits/gpu4-nid16-time-v1/`。保持 HEAD、代码和环境不变。

### 调度和预算

[调度器](scheduler.py) 按频率推进下表，各频率独立占用一个工作进程槽，阶段结束进程退出。

|阶段|设备|依赖及产物|
|---|---|---|
|bind|CPU|锁定历史来源和训练日文件|
|extract|GPU|逐日原量、梯度、数值对账|
|describe|CPU|正则、修正、分层和相似度|
|classify|CPU|整日折、K 曲线、训练模板、验证输入身份|
|panel|GPU|训练面板单路及全路干预|
|validation|GPU|所有固定候选和对照的前向|
|freeze|CPU|验证对账、确定方案、冻结清单|
|test_inputs|CPU|四频 freeze 回执全部验收后才绑定测试文件|
|test|GPU|仅原表和各冻结方案|
|finish|CPU|测试对账、参数和来源复核，四频完成后控制器汇总交付|

沿用 Share96 的可见卡与授权交集，包括 CUDA_VISIBLE_DEVICES、AUTHORIZED_GPUS、
NVIDIA_VISIBLE_DEVICES、SLURM_JOB_GPUS 和 SLURM_STEP_GPUS，未设置的项不限制。
双查完整物理清单并冻结 UUID 上界，恢复只能取交集。每 15 秒轮询，无计算进程且至少 18000 MiB 可用才尝试共享锁，
锁内重查，worker 仅看见一个 UUID 为 cuda:0。最多四张物理卡，每卡一个频率，有几张先用几张。
CPU 进程屏蔽 CUDA。回放重新竞争锁。常规提取遇到 CUDA OOM 时将 8 窗批次减半到 1，再减小对角概率的
128 行 query 分块至 1，从未写入的首窗重算。该频率本阶段后续日期沿用缩小后的上限。全网、自身、12 步及
拆批对照依次释放计算图。独立双窗核对只减 query，始终保留两个真实窗口。最小分块仍失败会阻断该频率。

按 affinity、cgroup 限额和 112 线程上限取小并保留余量，控制器 1 线程，CPU worker 至多 8、
GPU worker 至多 4，限制各进程 BLAS 和 OpenMP。可用内存取主机和各级 cgroup 剩余量的最小值，
保留 16 GiB，按每进程 20 GiB 峰值限制并发，I/O full avg10 超过 10 时不再叠加任务。
窗口按日载入，日内复用所有条件，统计按信号依次处理，单个完整向量张量约 0.46 GiB。
CPU2 和 checkout 各预留四频 × 18 GiB 加 5 GiB 及 60000 inode。每频预算覆盖原量和修正约 3.6 GiB、
各路各格统计约 5.7 GiB、相似度与模板约 1.2 GiB 及索引、表格和临时空间。恢复时在 CPU2 端扣除
已复核完整阶段的数组占用。交付前按实物和待复制缺口复查。
GPU 进程记录显存峰值、批量和重试，CPU 记录 RSS。所有阈值、种子和四个 run 的 SHA 见 [protocol.json](protocol.json)。

## 样本、模型和计算

[来源绑定](sources.py) 联合核对 [历史清单](../mstt_id_pretrain_ffn96/manifest.json)、
run_status.csv、checkpoint_comparison.csv 和 [模型配置](../../MSTT/configs/id_pretrain/road16_value32_tsf48_ffn96.json)。
同频 week 和 road 的 run ID 相同，只取 `road_<频率>_ffn96`。历史机器绝对路径仅作记录。
正式路径为 `xuancheng26/training_results_3s/datasets/variable_<频率>_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/pretrain_road16_value32_tsf48_ffn96/seed_42/<run_id>/best_checkpoint.pt`。
只加载五采样验证流入最优权重。run_status 的 best_epoch 从 0 起，比较表 epoch_no 从 1 起。
从当前挂载重建 TaskRun，核验 checkpoint 内模型配置、训练数据摘要、图和道路顺序、日历、split、物理定义、采样、
schedule、输入及共享目标 scaler，逐日校验文件身份和窗口。历史同频 K=4 类仅用于解释，复核标签、字符串路序和 NID 哈希。

实际模型为 AllSpC2All，Value32 加 NID16，无 TOD、DOW、Adaptive。单层时间注意力、全局空间注意力、
SwiGLU96，4×12、展平头、四状态守恒投影，共 60632 参数。按启用开关核实，停用宽度字段保留。
严格加载、eval、关闭参数梯度、AMP 和 TF32。运行前后对账参数和文件。没有优化器。

训练为 sampling seed 42，20 个完整日期，每日 277 窗，目标槽等于起点加 11，对应 00:55–23:55。
0–10 槽无目标，索引 valid_target 为假。DOW 按周一 0，日型用官方 arranged_rest，保留调休字段。
验证与测试使用原日期及采样种子 42–46。模型、采样和渗透率日程种子分别记录。
各状态顺序为 inflow、outflow、accumulation_start、accumulation_end，反标准化至车辆数，包含真零。

### 梯度和局部解

[梯度实现](gradients.py) 用临时 embedding hook 拼接 Value32 和独立的 `Z[B,1406,16]`，每窗在 12 步共享。
`residual = truth - final`，正值代表低估。I 是最终流入绝对误差，J 是最终四通道平均绝对误差加
0.5 倍投影前四通道平均绝对误差。逐批核对 J 均值与 conservation_objective。
net 对逐路标量求和再取负梯度，self 只取自身道路损失对该路的负梯度，cross 为 net 减 self。
j 是最终流入对自身表征的正导数。原模型负责普通前向、全网反传和干预。

仅基点自身一阶路径替换唯一的全局空间注意力。QK-Norm 后保留 Q 对全部键的 SDPA，K、V 先 detach。
按每头、每步、每个查询块对全部 1406 键作 logsumexp 得到对角概率 p。对头输出 a 加
`p (v-sg(v)) + sg(p (v-a)) dot(sg(q), k-sg(k)) / sqrt(12)`，sg 表示 detach。
这两项前向为零，分别补回本路 V、K 导数。原残差、归一化、输出投影、FFN、头和守恒权重均参与求导。
每批两次可导前向和五次向量反传，另有无梯度原始前向及固定面板核对。概率块上限为
`12 × 4 × 128 × 1406`，不建立道路对 Jacobian。

- 训练日期序号 0、9、19 的目标槽 11、96、155、216、287 覆盖尾批。按当日训练均流分近零和正流量四分位，
  每档固定抽一路。用原空间模块的单路标量反传核对 I、J、j，同时检查单窗拆批、按 12 步求和及 mean 还原全网分母。
  逐元素绝对限为 `1e-4 + 2e-4 × |参考值|`，双方范数至少 0.01 时另要求余弦 ≥0.999。
  最大相对误差分母下限为 1e-8。失败记录保留在 CPU2 的 pending 目录及对应 worker 日志，阻断该频。
- 每个校验日须有多窗联合前向与其中单窗的拆批对照。优先采用常规批次。若首个校验槽只有一窗，立即取同日
  下一窗配对，末槽取前一窗。补查只追加证据，主数组和窗口计数各写一次。最小双窗仍 OOM 时在 pending 下保留
  pair_oom.json，记录频率、日期、两个 sample_index、失败操作、批量、query 和显存，保留此前已核验的块。
- 每日原子块内的 qc.csv 记录 source（extract 或 pair）、有序 sample_indices、split_position、checked_index 和槽位。
  raw、final 的拆批行给出 max_abs、残差符号变化数 sign_changes 及路序和通道位置 sign_indices。保留原始
  I、J 和独立 j 比较，另用多窗预测固定两侧 MAE 次梯度，复核 I、J 的全网及自身导数（common_base）。
  符号变化仅作诊断，任一比较超差仍阻断。日块封存前和报告汇总时逐个校验日核对同日不同窗、拆批记录、
  分母、12 步及各槽分层抽路覆盖。QC.json 的 multi_window_checks 按日期列出多窗证据。
- 局部解 `delta = r j / (||j||² + λ)`，r 为最终流入残差。λ 取发现样本非零平方范数中位数的 1%。
  各日期折独立估计。训练内比较 0.1、1、10 倍。另按折重拟合两种替代强度下的全路分类，
  在 sensitivity.json 保存相对主方案的 ARI 及留出复现，不参与筛选。非有限或全零无有效解时阻断。
  单个标量不能唯一确定 16 维真实表征。按训练均流 ≤0.01 和其余四分位分层，分位点右闭。
  每个训练日上述五槽每档抽一路，随机种子为 `42 + 288 × 日期序号 + 目标槽`。
  [干预](replay.py) 只改该路 12 步，强度 0、0.25、0.5、1，另表记录全路同时改变。
  全路表中的 diagonal_only_delta_mae 只用各路自身导数估计，忽略跨路影响。
  network_delta_mae 由原模型实际前向得到。两者之差同时包含非线性和跨路效应。同窗标签得到的修正只作诊断。

## 时间复现与冻结

[描述统计](statistics.py) 对修正、I 的单位自身方向、I 和 J 的自身、全网、交叉下降向量、j、标量流入残差分别分析。
按日期平均后以固定路序展开，各信号在本模型坐标中独立计算。原量、去长期道路均值、去当日道路均值为三套描述口径。
等路权先将每路向量归一化。向量范数 ≤1e-8 不参与有效方向或符号分母，真零单列。
保留逐日和跨日期矩阵、前后各 10 天交叉矩阵、相隔分钟曲线、DOW/日型配对、逐路时间模式与边界强度。
分半比较中分别估计两半的道路均值。effects.csv 另列各组占全网的原量能量比例。
对日期平均后的矩阵分解总均值、道路、时间和双中心化交互，核对能量与重构。前后半交互及边界相关只作描述。

[分类](classification.py) 使用训练清单日期序号模 5 的完整日期折，每折 16 天拟合，4 天留出。
所有拟合量只来自折内，包括 λ、均流层、道路均值和模板。基础模型已见过这些日期。
先全路统一，再对主信号按折内均流层重拟合并在同组评估统一分类。主分析对 delta 和 I_unit 分别去道路均值，
后者先将逐窗 I_self 归一化。用 277 行的精确 Gram 矩阵执行欧氏 K-means++ 与 Lloyd 迭代，
K 取 1、2、3、4、6、8、12、24。每 K 初始化种子 42–46，最多 200 次迭代，未收敛或空类记无支持。
选最小惯性、再按种子排序，允许不相邻同类。保留全部标签、初始化及折间 ARI、边界和闭区间片段。

- 留出日按完整道路 × 时间张量求方向余弦和相对 Frobenius 重构误差，类内外按非对角 TOD 对求余弦。
  零对照将留出日所有道路同步循环错移 `24 + (53 × 日期序号 + 17) mod 230` 个有效槽。
  每日是一个重复性单位。逐日去均值结果不用于预测。
- 对照包括静态 K=1、按实际槽等宽、小时、07–09 和 17–19 两峰及其他时段、逐 TOD、DOW 和官方日型。
  周期平滑把实际槽上的常数和傅里叶正余弦成对正交化，偶数 K 的末对各乘 0.5，平滑矩阵迹为 K。
  df 是每路每维固定划分的均值数或平滑迹，未计搜索标签和选参的复杂度。日历对照只按训练日拟合静态均值。
- delta 分类、I_unit 分类、等宽、平滑各按 20 个留出日平均相对误差、再按小 K 排序，去掉 K=1，
  各最多保留两个有完整支持的 K，按最少可用数统一预算。模板一律用训练期原量 delta 求均值或平滑，另含静态和逐 TOD。
  每窗仅查真实目标槽一次，所有道路同时加表，12 步共享。验证按五采样平均流入 MAE 为每族选一个 K 和统一强度，
  平局先小强度再小 K。零强度复用同批原表。写入各频 `freeze/selection/frozen.json` 和四频屏障才打开测试数据。
  冻结方案及测试汇总保留候选 k 和模板哈希。correction_enabled 表示修正实际生效，effective_k 为生效 K，
  k_selected 表示验证确定了生效 K。静态和逐 TOD 为固定对照。零强度沿用原表，验证未确定有效 K，
  effective_k 为空，平局 K 不进入验证所选方案的留出胜数、折间 ARI 或跨频结论。统一预算为零时，
  正文逐 K 列出缺少完整支持的族及原因，并列出因其他族缺少支持而未评估的族。
  测试仅回放原表与各族锁定条件。每个采样种子与历史原表流入 MAE 的绝对容差 1e-3。
  ΔMAE 为同窗方案减原表，负数表示改善。报告逐日、逐种子、等权均值及样本标准差，五种子共用一次训练。
- date_transfer.csv 保留训练折逐 K 的留出、错移和折间 ARI。报告并列同 K 平滑、独立冻结平滑、静态修正、
  分半交互和逐路边界证据。多数日期和误差符号是描述性判断，不能解释为显著性。
- cross_frequency.csv 的 view 对应各信号的 road_all_raw 或 road_all_equal 相似矩阵。correlation 取共同有效的
  严格上三角元素，valid_pairs 记元素数，二者与 K 无关。仅 raw 的 partition_view 为 road_all_raw，
  标签取各频全训练日去道路均值后的独立 learned 拟合。两侧均有支持时 partition_status 为 fitted，
  给出 ARI、共享边界数 shared、并集数 union 与 Jaccard，缺少支持时标为 unsupported。equal 表示等路权，
  未独立拟合，标为 not_fitted，划分来源及标签指标留空。候选族 equal 指等宽分时。
  正文跨频摘要只用 raw 的 delta，逐 K 统计有拟合支持的频率对，独立于验证选参，不合并模型坐标。

## 文件与查询

正式交付在 `analysis/mstt_nid_time_audit/report/gpu4-nid16-time-v1/`。CPU2 保留 evidence 原件。
每块写入独立暂存目录，带内容清单和 SHA-256 后原子改名。逐阶段 complete.json 绑定登记、上游回执和完整块列表。
交付前后全量复读，manifest.json 的 payload.files 记录文件字节数、形状、类型、顺序与哈希，
tensors.json 记录按日期拼接顺序及去掉 NPY 文件头的连续 C 序字节哈希。单文件严格小于 90,000,000 字节。
每个完整 FP32 向量张量为 `[20,277,1406,16]` 共 498,511,360 数据字节。按日期和信号无损分片。
不交付原训练窗口、模型 checkpoint 或优化器。

|相对各频率目录|含义|
|---|---|
|bind/train_source|来源文件哈希、原配置、日期与路序索引、缺失掩码|
|extract/日期|raw、final、residual、residual_raw、abs、abs_raw、I_self、I_net、J_self、J_net、j、逐窗索引、数值 QC|
|describe/日期|delta 和 magnitude，后者依次为范数、相对 E 范数、线性预测改变量、预期绝对误差变化。另有灵敏度与方向冲突表|
|describe/信号|tod、dow0…6、dow0…6_tod、arranged_rest0…1_tod 的 mean、std、support。道路在首轴，DOW 池化的 TOD 轴长度为 1|
|classify/信号_折号 或 信号_all|日期分配、成员支持、完整 partitions.json 及留出曲线。templates 为冻结前的训练查表候选|
|panel/日期|single_road.csv 和 all_roads.csv 分开记录诊断|
|validation 或 test / 种子_日期|window_mae 按方案、窗口、状态保存，windows.json 给出配对键与条件顺序|
|freeze/selection、finish/scores|验证、测试的逐日、逐采样、汇总及历史对账|

support 末轴依次为样本数、有效方向数、真零比例、含零近零比例、单位向量平均的长度、
有效样本对数、平均两两方向余弦、有效坐标对数、同号率、平均向量范数。std 为总体标准差。
DOW 池化包含同日不同时刻的配对，其他 TOD 格只比较不同日期。冲突率按有效夹角大于 90°，
抵消率为 `1 - ||net|| / (||self|| + ||cross||)`。空白或 NaN 表示无支持。

交付后从仓库根目录使用 [query.py](query.py)。单点查询只访问指定日期分片。
`road_view` 按日期顺序拼接后转轴，返回无损的 Road × Date × TOD × Feature 视图。

```python
from analysis.mstt_nid_time_audit.query import lookup, road_view

row = lookup("30min", "2023_04_01", "08:00", "34180200019")
print(row["residual"], row["I_self"], row["J_net"], row["I_cross"], row["j"], row["delta"])
delta = road_view("30min", "delta")
print(delta[row["road"], 0, row["target_slot"] - 11])
```
