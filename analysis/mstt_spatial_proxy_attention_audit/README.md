# MSTT SPA8 四频实验与逐代理审计

本目录交付执行代码。下面命令只用于另行授权后的 GPU4 会话。当前实现没有附带训练或审计结果。

## 实验边界

父配置为 `MSTT/configs/time_decomposition/tod_jointhour.json`。新配置为
`MSTT/configs/spatial_proxy_attention/spa8.json`，实验 ID 加 `_spa8`。仅替换 E 的 S 插槽。
本 checkout 没有 `reference/TLAST/`，直接依据
`reimplementation/tlast/model/tlast.py::ProxyEncoderLayer` 移植最后位置 readout、
node2proxy、proxy2node。保留 MSTT 的时间模块、外部 pre-RMSNorm、残差、SwiGLU、
预测头、守恒投影、训练器和初始化。新增 Linear 改变后续参数的随机数消耗，同一 seed 不代表逐元素相同。

- AllSpC2All，12 个 5 分钟位置重建最后位置。模型头输出 [B,N,4]，训练器增加单步轴。
  只认 independent_fcd_v1。Value32 加 speed/count 辅助门，NID16、TOD8、官方工作/休息日
  JointHour8、Adaptive32，D=96。时间 RoPE，单层 TSF，FFN176，flatten，projected/all，
  raw loss 0.5，一致性 0。CLI 默认保持不变。
- H 为时间残差后的 spatial_norm 输出。Linear(1406,8) 沿道路轴作用在 H[:,−1]，
  每槽一个标量偏置，产生 [B,8,96]，在全 12 步广播。W 保留符号。两套独立的、有偏置的
  Q/K/V/O 投影，均为 96→96。各自 Q/K 使用 RMSNorm(24, eps=1e−6)，这是 MSTT 适配。
  [B*T,4,L,24] 先转置回 token 在前再合并，避开原单头 mix 布局。
  C 为每头 8×1406，B 为 1406×8。无空间 RoPE、拓扑过滤、门控或稠密道路注意力。
  仅在 B*T 轴分块 64，训练用 non-reentrant checkpoint，两个 SDPA 训练 dropout 0.1，评估为 0。
- 按源码计，readout 11,256，每段 37,248 投影参数和 48 个 norm 参数。S 共 85,848，
  E 的 S 为 36,912。模型总量预计分别为 748,400 和 699,464，运行时由 named_parameters
  与 checkpoint 账本核验。Wo1 会混合头，B_g C_h 还需要通道投影和偏置才能解释冻结路径。
  同编号头的 B C 不能代表整体算子。真实 Wo2 输出按头、槽位拆分，偏置单列。
- 四个 dataset_id 为 variable_{30min,1h,2h,day}_p5_p15，每个从头训练一次。
  train sampling seed 与 model seed 均为 42，validation/test 用五份 42–46。
  schedule 按数据 manifest。100 epoch，16/32，AdamW 0.001、wd 0.0001，
  cosine 与 5 epoch warmup，MAE、clip 5，三处 dropout 0.1，FP32，关闭 TF32，
  zscore、mapped、chunked_eval、零 loader worker、监控开启，无早停或截断。
  依据五份 validation 的 final inflow MAE 均值选 best_checkpoint.pt，单位为车辆数。
  保留 best_by_loss 及全量正式结果，test 只作最终评价。
- 不对旧 E、sparse 注入权重。非 SPA 缺省代理数字段为 null，SPA 需要显式整数 8。
  复用模型身份比较与 strict 加载。监控在 update_modules.csv 分列 readout、node2proxy 和
  proxy2node 的采样梯度及实际 AdamW 位移。原 N×N 熵探针标 NOT_APPLICABLE。
  机制审计只对 best_checkpoint 的冻结权重进行。

## 授权后的执行与恢复

进入 GPU4 的 `exp/mstt-attention-lowrank` 干净 checkout，使用该机 .bashrc 的环境与四个 TRAFFICFLOW 根。
跨机 worktree 仅在任务环境设置实际的 `TRAFFICFLOW_CODE_ROOT`、`GIT_DIR` 和
`GIT_WORK_TREE`，保留原机的 worktree 指针。CPU2 无 DNS 别名时，先从 fstab、挂载信息和
CPU2 历史任务记录确认服务器，再设置 `SPA8_CPU2_SOURCE` 与 `SPA8_CPU2_MOUNT` 为
findmnt 的完整 SOURCE 和 TARGET。控制器和 worker 同时核对这两项与远端路径。
CPU2 侧必须先从真实配置确认两条绝对路径。仅向本任务进程提供以下绑定，无需修改 .bashrc。

| 环境变量 | 含义 |
|---|---|
| SPA8_SCRATCH | GPU4 看到的已挂载 CPU2 临时根，独立于本地 TMP、代码与数据子树 |
| SPA8_CPU2_TMP_ROOT | 对应 CPU2 上从导出目录解析的绝对临时根 |
| SPA8_CPU2_OUTPUT_ROOT | CPU2 上官方输出根，必须对应 GPU4 的 TRAFFICFLOW_OUTPUT_ROOT |

runner 核验 hostname、branch、Git SHA、配置、Python 环境、findmnt 的源和挂载点、
CPU2 名称或 DNS 地址、导出相对路径、可读写性与剩余空间。依赖 Linux、cgroup v2、
nvidia-smi、PyTorch、NumPy、SciPy 和 matplotlib。只支持可直接还原远端路径的 NFS/NFS4
或 SSHFS。存在 bind mount、别名、容器路径或环境差异时先解决核验失败，禁止退回本地盘。

在仓库根执行，以下用同一个示例审计 ID 表示各动作，按需选择。plan 会检查运行环境和容量，
不创建训练 ID。run 创建并冻结四个独立 run ID，前台串行推进各阶段。其余动作需已有计划。

```bash
python -m MSTT.run_spatial_proxy_attention plan spa8-r1
python -m MSTT.run_spatial_proxy_attention run spa8-r1
python -m MSTT.run_spatial_proxy_attention status spa8-r1
python -m MSTT.run_spatial_proxy_attention resume spa8-r1
python -m MSTT.run_spatial_proxy_attention audit-only spa8-r1
python -m MSTT.run_spatial_proxy_attention report-only spa8-r1
```

正式后台执行可在独立 tmux 会话运行
`python -m MSTT.supervise_spa8 run <id> --nid-dir <目录> --commit-delivery`。
监督进程在失败时等待旧 worker 释放控制锁，按同一计划 resume，最多三次尝试。
STOP 阻止重试。监督状态在控制根的 supervisor.json，日志重定向到 CPU2 scratch。
仅显式指定 --commit-delivery 时，在 COMPLETE 后重新核验目录、分片拼接哈希、
暂存范围与 blob 大小，单独本地提交本 ID 的交付目录。不会 push。
原始 NID 可取自 gpu1-base-ffn-functional-p5-p15 的 road_class_assignment 表，
按各频 E 检查点、提交清单和道路顺序核对，保留 nid_k4 原编号及 CSV 来源。

可选在 run 加 `--nid-dir <目录>`，提供已认证的 `<频率>.json`。需要 dataset_id、version、
fit_split=train、按字符串原序的 node_ids、0–3 的 labels、可追溯的 source 文件及
source_sha256。启动时锁定文件哈希。缺失或不符合时记 ORIGINAL_CLASS_LABELS_UNAVAILABLE。
不另拟合 NID 类别，不参与训练。E 候选先检查已知 run ID，再按目录名检查同频正式父配置，
核对训练数据、图、节点序、划分、scaler、配置、选择规则、完整性和官方预测。缺失记
BASELINE_MISSING，保留独立 SPA 审计。已绑定对照的身份或数值不一致按 QC 失败处理。

- 控制根为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_spa8/<id>/`。
  plan.json、status.json、attempts 中的命令、PID/start ticks、心跳、失败栈和收据保留。
  在控制根放置 STOP 停止新派发，等现有 worker 退出。移开 STOP 后 resume。
  子进程继承控制锁及 GPU UUID lease，控制进程丢失时先等旧子进程退出。
- 每个阶段最多四个进程，每进程至多八线程，最多 32 线程。按 affinity、CPU quota、
  可用闲核、MemAvailable 与 cgroup 余量缩减，额外保留 16 GB，训练每任务预留 32 GB、
  其余 16 GB。GPU 只认空卡，无 compute PID、利用率 ≤2%、已用 <1024 MiB 并满足
  queue_logic 的显存余量门槛，取得原 gpu_uuid_locks 后复查。每卡一个 worker。
  CPU 归档和聚合不占卡。最终报告单进程。NFS 计数是挂载级共享流量，SSHFS 无该计数。
- 批量工作区为 `$SPA8_SCRATCH/mstt_spa8/<id>/`。task_runtime.bulk_workspace 仅为
  本任务绑定 trafficflow/tasks/<run_id> 和 cache/window_cache，不改机器 TMP 或调度器锁。
  映射只读，原生逐窗顺序写，donor LRU 上限 32 窗，GPU 候选同阶段最多合批 4 个。
  训练前锁定实际源文件哈希。配置或上游漂移、损坏收据会阻塞复用。每个 UID 完整落盘后
  原子登记收据，.partial 不参与验收。CPU 汇总以频率为恢复单元。
- 训练阶段遵从 assess_run。已提交 last 恢复同 ID，训练结束后只缺最终文件时走 finalize_run。
  补评价先用 bind_runtime_config 解析保存配置中的逻辑路径，再把 mstt_locations 的
  write_base 显式交给 TaskRun。按 task、dataset、experiment、seed 和 run_id 重建的路径
  必须与本次 CPU2 scratch 上的 temp_run 一致。重新进入 bulk_workspace 仍按同一 ID
  定位临时目录和映射缓存。已有调用方可省略 write_base，从已有规范目录定位实际写入根。
  严格加载缺失评价对应的 winner，不改持久化配置、正式布局或训练轮数。监控重放也解析输入路径。
  正常 format-2 训练器会清理用于恢复的 last，保留全部实际发布文件。发布通过
  publish_mstt_run → task_runtime.publish_result 执行完整拷贝、逐文件比较和完成检查。
  发布失败同 ID 重试。audit-only 从发布核验开始，不启动训练。
  `$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/datasets/<dataset_id>/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/<experiment_id>/seed_42/<run_id>/`
  已在 CPU2，清单登记全目录大小和 SHA256，不再重复归档。
- 失败频率保留现场，其余频率继续，整体 INCOMPLETE。跨频配对、挂载、资源、数学、
  数值、哈希或覆盖错误不能写 COMPLETE。先核对 status 和对应日志。报告重建用已封存频率证据。
  若已存在正式目录，report-only 只在 CPU2 的 delivery-* 重建并记录路径，绝不覆盖。
  恢复时允许同 ID 打包中断留下的未跟踪分片目录，report-only 也允许同 ID 的未跟踪正式目录。
  其他未跟踪文件和所有已跟踪改动仍会阻塞执行。中断分片保留，重新打包使用新目录。

## 样本、干预与预算

本分支未找到可认证的 r2 清单，使用独立确定性 UID，不宣称与旧审计相同。
按 split_manifest 的日期和实际日历核验 20/4/5 天。每个自然日完整 277 窗。
早 [07,09)、平 [10,16)、晚 [17,20) 要求 12 个位置都落入相应区间，
取离 08/13/18 点最近的合法目标，平局取早。target=start+11。每频 train 60 窗、
验证 60、测试 75。四频 780 窗，在首日三时段 seed42 取 36 锚点。
全部 val/test 共 108 个真实时空组、540 个采样窗。跨频与跨 seed 同目标逐窗检查标签。

| 条件 | 每窗 | 窗数 | 候选 |
|---|---:|---:|---:|
| remove/zero/only 各 8 + identity、B 均匀、Wo2 后清零 | 27 | 540 | 14,580 |
| P/C/B 各 LOO 整组 λ=0、0.5，单槽 λ=0，整组环换 | 33 | 540 | 17,820 |
| 单头删除及清零、t0/t5/t11 联合头局部删除、28 对联合删除 | 116 | 108 | 12,528 |
| keep 1/2/4/6/8，训练贡献排名和三套随机排名 | 20 | 108 | 2,160 |
| 生成路径 top32/128 与三套同规模随机道路，逐槽 | 64 | 108 | 6,912 |
| P/C/B/Z 训练均值、P 时段均值、C/B 均匀、逐步 P、单头 C/B 均值 | 71 | 108 | 7,668 |
| 两种 donor，各 P/C/B/Z 单槽及全组 | 72 | 108 | 7,776 |

共 69,444 个候选，seed42 每窗 403，其余每窗 60。λ=1 共用 identity；
B 全组均匀只测一次。另有 SPA 780 次原生前向、可用 E 最多 780 次、
36 锚点各 3 次整模型 QC、780 次显式重放及 72 次锚点后缀对齐。
同卡计时 batch 1 和 32，每种算子预热一次、同步重复五次，每模型最多 14 次完整调用
（含取空间输入的两次调用）。OOM 单列。以上与训练的 epoch/batch 分开计量。

- 生成 P 在窗级共享，仅 current_step 显式按 t 生成。P 改动沿两段传播。
  C 保留 V1，重算 U、Wo1、所有阶段二头。Z 直接带入内容。B 使用接收方归一化后的
  Q2、K2 和原 V2。remove/only/keep 在 Q2 K2ᵀ / √24 的槽位轴屏蔽删除项为 −∞
  后做 softmax。全部保留直接复用 B，单槽保留写 one-hot。替换单列 j 时该列写参考概率 r，
  其余列用屏蔽 j 后的接收方条件分布乘 1−r。r=0 等价于删除，r=1 时其余列严格为零。
  全组替换直接使用合法参考。无合法槽位、非有限 logits、非法概率或越界编辑均中止。
  zero 固定 B 并移除指定 J 贡献，保留 Wo2 偏置。
  zero_update 在 Wo2 后清零。所有条件复用真实 FFN、head 和 projection。
- 同日 recipient 早、平取晚，晚取早。跨日选 split 内下一日期同一时段，末日循环。
  同状态环换为 recipient 42←43←44←45←46←42。LOO 不含自己。额外观测只作 oracle。
  训练参考只用 train 60 窗，按同频、头、位置、槽位拟合。三个随机 seed 为 42、174、2026。
  训练 W/C/B 画像以 30min 为参照做 Hungarian 匹配，报告时段稳定性、未对齐与随机成本。
- 推理 eval、inference_mode、FP32。显式 softmax 与生产矩形 SDPA、单槽置换等价性、
  自身交换、全模型 hook 与真实后缀的 ALL 和 LAST 对齐。相对容差 1e−4，隐层绝对 1e−5，
  物理尺度绝对 1e−3 辆（允许反标准化放大浮点差异），概率行和 1e−5。
  验收不设精度门槛。按日期等权，先日内平均；另存 pooled、逐 seed 和 sample std。
  非负和观测下界分别记录严格违例与 1e−6 容差、幅度和逐窗非恶化。守恒残差 end−start−in+out。
  相对 MAE 和 WAPE 用百分数，零分母及缺失支持为 NaN/NA。采样重复只描述组内变异。

### 同状态采样统计

每频、每个验证或测试 split 单独计算。每组固定日期、时段和目标位置，按 42–46 排列五份采样。
设 T=12、H=4、R=8、N=1406、D=96、d=24。下表列出单窗原生轴和平方差求和后保留的轴。

| 表示 | 原生轴 | 求和轴 | within / between / fraction |
|---|---|---|---|
| P | R,D | D | R |
| C | T,H,R,N | N | T,H,R |
| B | T,H,N,R | N | T,H,R |
| U | T,H,R,d | d | T,H,R |
| Z | T,R,D | D | T,R |
| output 道路贡献范数 | T,H,R,N | N | T,H,R |
| J 合成 context | T,H,N,d | N,d | T,H，禁止按槽位解释 |

within 先算各 seed 相对组均值的平方差和，再依次对 seed 和组取总体均值。
between 计算组均值相对总均值的平方差和，再对组取总体均值。fraction 为 within 除以二者之和，
零分母为 NA。报告只沿保留的时间和头轴求均值，P 直接保留八槽，Z 只平均时间。
B 的环换、跨时段和跨日期距离均先在每条道路的八槽分布上算逐槽 JS 分量，再沿道路取均值，
误差关联也保留槽位。C 在道路分布上算 JS。其他表示保存欧氏距离和余弦，零范数时余弦为 NA，
零方差时相关系数为 NA。组内方差描述观测扰动敏感性，不能直接认定为有害噪声，需结合 LOO 和环换结果。

## 证据索引与交付

训练前 inputs.json 绑定原始 NPZ、输入与目标 scaler、图、节点顺序、划分、日历及数据集清单。
首次捕获记录实际映射目录、各 manifest 与 NPY，核对原始来源。archive.json 记录 SPA 正式目录，
official.json 按 SPA 和已选 E 记录正式文件的规范路径、字节数和 SHA256，覆盖配置、winner、
历史、元数据、监控、各 split 与 seed 的指标、预测及身份文件。核对 run、inflow winner、
样本数、索引、目标位置及子样本标签。已启用 NID 的标签与来源文件一并锁定。
首次缺失的条件性对照保持缺失。绑定后不重选 E、不降级 NID、不刷新变化的来源或迁移旧清单。

聚合前先复核来源。首次封存、已封存恢复和 report-only 共用 acceptance.py 的只读验收。
验收重读真实来源和明细，按锁定日期、时段与 seed 重建每频 60/60/75 个 UID、9 个锚点和
135 个干预窗口。逐窗核对收据、训练参考、donor、controls、缓存、原生及干预预测、QC 和
roster 顺序，按明细核对各 key 的窗口数及分层支持。每频 17,361 个候选，四频 69,444 个。
这些校验不增加候选或模型前向。核验大文件会产生额外顺序读取，report-only 仍需挂载所有已绑定来源。
任一文件、协议或覆盖不一致时保留现场并阻塞。COMPLETE 表示证据与验收完整，不代表 SPA 优于 E。

每频 scratch 的 cache/<UID>.npz 保存 H、残差、全量 FP32 概率、QK-Norm 后 Q/K、
V/U/Z/J、Wo2 方向和 update。投影前输入来自 H、P、Z，未归一化 Q/K 可由同一
checkpoint 的 q_proj/k_proj 重建。生产模型不挂常驻 hook。仅这些大缓存留在 CPU2。

正式交付到 `analysis/mstt_spatial_proxy_attention_audit/report/gpu4/<id>/`。
顶层 REPORT、SUMMARY、PLAN、RULES、IDENTITY、QC、COVERAGE、RUNTIME、BLOCKERS、
ARTIFACT_MANIFEST 及 figures、tables 按频率关联。PLAN.design.scopes 由 key 连接操作。
各频 manifests/identity.json 以 UID 连接日期、seed、道路顺序、源文件与检查点，
donors、controls、operations、receipts 给出上游和替换张量摘要。各频 tables 有官方全量指标、
成本、参数、监控。详细表合并为 arrays 下的无损 NPZ，避免庞大的长格式 CSV。

| 路径 | 轴与口径 |
|---|---|
| parameters、readout、labels、references | W/b、偏置、道路度数、train 真实流入均值三分位及打乱标签、训练均值 |
| native/<UID>、anchors/<UID> | P/Z、标签、目标位置观测、原生预测；锚点另存两段完整矩形图及真实贡献因子 |
| descriptive/<UID> | 每窗 P、Q1、U/Z/K2/V2 画像，C/B 熵、支持、相似度、实际贡献、分层质量和 lift。分头量通常为 t×head×slot，B 行统计为 t×head×road |
| roads/<split>_<period> | 收集、分发、J 和输出贡献等逐道路均值，t×head×slot×road。道路度数为双向去自环，4 表示至少 4。快照计数与有无流入分列 |
| sampling_<split> | 真实组、环形配对距离、观测与误差关联。组内方差与组均值方差均按总体分母；B 为各槽 JS 分量，output 为投影贡献范数的道路画像 |
| interventions/<UID> | keys 顺序的 FP32 物理预测 [条件,raw/final,道路,四状态]，结合 native 的 SPA 和 y 可无损复算逐节点误差变化 |
| windows/<UID>、scores_<split> | scores 和配对差按 [key,stratum,raw/final,状态,MAE/RMSE/WAPE]；另有日期、时段、day_type、seed、最差日、支持和物理检查。E 行为 E 减 SPA，中文报告反向展示 |
| node_metrics_<split> | 每个 key 的逐道路 pooled 指标。pair_effect 使用双删 Δ 减两单删 Δ，只解释非线性交互 |

预估映射约 62 GB，C+B 约 3.37 GB，H/残差与其他缓存约 36 GB，正式干预预测未压缩
约 3.12 GB，锚点约 0.63 GB，其余统计、物理、分组和图表预计数 GB 至十余 GB。
初始预算为 scratch 220 GB、output 40 GB、checkout 32 GB。交付前按实际体积另留 Git 空间。
每个文件最大 89,000,000 字节，超出则按 part 序号从 0 开始按字节拼接，核验原始 SHA256 后
再读 NPZ。分片不可单独解压。CPU2 保留未拆原件。全量逐文件核验后才原子发布正式目录。
未来单独提交正式审计目录，提交前检查暂存文件和待推送历史中的 blob 大小。禁止将训练原件、
scratch 缓存、未拆超限文件或 LFS 指针放入提交。前台 runner 不提交、不推送。
