# GPU4 双城当前片流入重建

## 东莞与 Tartu 5%–15% · 20261230T1522Z

历史入口只在观测建模工作树根使用。先从主机配置和 findmnt 核实 CPU2 的 NFS 导出源，
确认 GPU4、分支和四个根。下面的批号持久标识一次授权，恢复沿用同一批号。
控制目录保留原机共享物理 UUID 锁。调度器只准入多次采样均无进程、显存处于空卡水平、
利用率为零的授权设备，任务与 UUID 锁交给单卡进程。全程最多同时四张。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261230T1522Z
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
export PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -B -u -m MSTT.city_reconstruction run
```

同一环境下查询用 `python -B -u -m MSTT.city_reconstruction status`。
排除故障并复审后用 `python -B -u -m MSTT.city_reconstruction resume`。
存活控制器接到恢复指令后重新读取提交与计划。控制器退出后可直接恢复，
先查任务锁、物理卡锁、PID 与启动时刻。按轮原子保存优化器、模型、调度器、
随机状态、取样顺序、耐心和两个选择槽。GPU 已完成时只补 CPU 核对和发布。
调度结束时用 24 份单项回执更新最后一次心跳。`status` 分开显示调度结束时间
和两城比较验收时间。后者为 `pending` 时仍需核查汇总进度。
调度已结束时 `resume` 保留原派发记录和执行版本，只接续交付。已有 `accepted.json`
时复核本批 CPU2 原件、报告与索引，不再申请 GPU。每种配置仅生成一个 run。

两城从 CPU2 输出根下同城 training_data 只读取得 20261230T1414Z 正式包。
R9、R8 各取 p5_p15 的 30min、1h、2h、day。按城市、清单、频率、任务对、
采样号、划分与日期缓存 288 片原值和发布的标准化值，日内 277 窗。
使用正式读取器及本城日历，跳过宣城专用采样配置、映射缓存与调休表。
模型和训练采样为 42，五采样验证按流入原量纲 MAE 选最早最低轮。严格回载、
复核通过后才读该任务的测试窗口。禁止测试集选轮。

- TimeE 取 tod_jointhour 父配置，六输入四态输出。保留全批 16、残差层 RNG、
  原生监控和全局注意力。评估批 32 按 8 分块。探针复用本城张量。
  更新监控逐条保留 JSONL，派生 CSV 在每轮保存断点前和收尾时全量刷新。
  全日监控按发布节点次序逐列汇总，保留每条路的全部窗口。
  Tartu 整批时间注意力的 67,168 条序列超过 CUDA 内核首维上限。仅在超限时
  将连续两条序列的独立头排为 [33584,8,12,24]，一次执行 SDPA 后恢复原顺序。
  每条序列仍为四头、12 片，空间注意力和整批 Dropout 不变。
  首轮断点前的失败现场移入原尝试的 before_first_checkpoint，重启后对照初始参数摘要。
- STAEformer 用原生全局无掩码注意力，空间头以补零对齐的 FP32 SDPA 分块计算，
  按原 38 维缩放。每 3 窗累积到 6，尾批按实际长度加权。耐心 20。
- STID 的投影输入为 36 列，批量 64。两个基线直接接收 I2I，整数身份独立传入。
  三模型均保留尾批，逐点预测不截负、不掩零。

CPU2 暂存由 task_runtime.tasks_root 解析。批次目录 city_reconstruction_<批号> 内有
plan.json、versions、attempts、receipts、dispatch.json 与 accepted.json。正式输出从
`<city>/training_results/` 起按实验路径组织。单项核对在实验同层 audit，
公共比较在本城 audits/city_reconstruction，回执在本城 registry/experiment_delivery。
本地控制记录在 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/city_reconstruction_<批号>/`。
报告和索引须再复核并单独本地提交。

## GPU4 芝加哥与 Tartu 5%–35% · 20261231T1434Z

新批次以同一批号隔离，保留上面的历史入口。先在 GPU4 本工作树确认 CPU2 挂载和本机共享锁。
下面的独立 CPU 阶段在两天原始 FCD 上复演正式名单，封存唯一的日级测试观测。
使用已有 g++、zlib、TrafficFlow Python 环境。无需训练或旧预测。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261231T1434Z
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT" TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -B -u -m MSTT.city_reconstruction.span
```

恢复沿用同一条命令。批次暂存目录中的 schedule.json、扫描摘要、sealed_observations 和
receipts/observations.json 依次锁定日程、逐秒扫描、封存和验证。原件在
`tartu/training_results/audits/city_reconstruction/20261231T1434Z/products/observations/all/g01`。

在同一环境用 `python -B -u -m MSTT.city_reconstruction.preflight` 冻结 matrix.json，核对
两城各 12 个来源、参数、输出与单项审计路径。先从对应 GPU4 旧运行的归档核对配置和
初始化摘要，差异写入各项 reference。只复用原包的训练期 scaler。旧权重不参与。
预读训练采样 42、验证 42–46，按 8 个城市与频率组合存紧凑日矩阵，完成标志为
preflight.json。中断后重复同一命令，沿用通过摘要核对的单元。测试窗口按单项回载门禁读取。

Chicago 移植自 1154d6000024e4ccba078467d4312e89802cfae5 的 GPU4 I2I 及其父模块。
数据入口为 dataset.SHRP2.training.package.read_scene。保留 200 片、未知星期和常量星期身份，
TimeE 辅助门隔离初始化随机流，超限的时间序列每 32768 条一块，STAEformer 查询块 1024。
Tartu 继续用本城星期和 288 片，TimeE 超限时重排独立头，STAEformer 沿用整网高效 SDPA。
两者都保留 38 维原始缩放和全局键值。

### 正式训练与交付

在同一工作树、同一 GPU4 TrafficFlow Python 环境和上文 `20261231T1434Z` 的环境变量下，
去掉跨树的 `PYTHONPATH`。先完成 span 和 preflight，再从工作树根启动一个持久会话。
任务和控制目录分别由 `task_runtime.tasks_root()` 和 `task_runtime.scheduler_dir()` 解析。
每次会话使用独立日志文件，避免覆盖中断记录。

```bash
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
W="$TRAFFICFLOW_OUTPUT_ROOT/.trafficflow-scratch/gpu4/tasks/city_reconstruction_$TRAFFICFLOW_BATCH_ID"
export TMPDIR="$W/cache" TMP="$W/cache" TEMP="$W/cache"
mkdir -p "$W/log" "$W/cache"
session="tf_run_$TRAFFICFLOW_BATCH_ID"
log="$W/log/run_$(date -u +%Y%m%dT%H%M%SZ).log"
tmux -L "$session" new-session -d -s "$session" -c "$TRAFFICFLOW_CODE_ROOT" "exec $(command -v python) -B -u -m MSTT.city_reconstruction run > '$log' 2>&1"
```

按需使用下列命令。查询和恢复均沿用原身份及主机设备授权。

| 入口 | 作用 |
|---|---|
| `python -B -u -m MSTT.city_reconstruction status` | 查询控制器、队列、轮次、发布、关闭和联合验收 |
| `python -B -u -m MSTT.city_reconstruction resume` | 修复并提交后通知存活控制器，或在持久会话中接回原队列 |
| `python -B -u -m MSTT.city_reconstruction deliver` | 仅在队列关闭后重入 CPU 联合审计、回执与索引核验 |

本地 `trafficflow/control/city_reconstruction_20261231T1434Z/` 中 controller.lock 保护
state.json 的预约、启动、退出和恢复，heartbeat.json 列出当前阶段。每次使用主机原有物理 UUID
锁和任务锁，两个文件描述符均传入实际进程。检查 plan.json、版本、PID 及启动时刻、心跳、
attempts 下的进度和锁，存活任务继续，已完成项从原位回执恢复。首次退出后仍限四张。
空卡优先。全机 6 次、持锁与工作进程各 4 次复查。共卡只用本批同型号、同城市、同模型形状、
同精度、分块和监控、覆盖全阶段的完整空卡峰值，另留外部增长预算和 2048 MiB 余量。
每 2 秒复查，发现风险时本进程退出并从最近完整轮恢复。竞争或退让返回 75，保留尝试证据。
实际错误按故障处理，保留失败现场，先复核影响范围再恢复。正式发布前及发布后分别在 CPU
校验选轮、断点、首尾批、逐点复算与日程身份。训练发布后立即原位核验 CPU2 回执。

单项审计在各训练实验目录下 `audit/{last_slot_validation,current_slot_qc}/20261231T1434Z/g01`，
分别对应芝加哥与 Tartu。联合审计原件在 `shrp2/audits/last_slot_reconstruction/` 和
`tartu/training_results/audits/city_reconstruction/` 下的 `20261231T1434Z/products/report/all/g01`。
两城回执由各自 `training_results/registry/experiment_delivery/objects/` 管理。
dispatch.json 记录队列关闭，accepted.json 记录两个联合审计。两者均须核实。
仅分别交付 `analysis/{shrp2,tartu}/20261231T1434Z/report.md` 和本批实验索引，人工复核后本地提交。
