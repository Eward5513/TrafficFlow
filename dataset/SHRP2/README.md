# SHRP2 L38 Chicago 独立数据审计

本入口只处理已有的 [USDOT 5js8-2ffg](https://data.transportation.gov/d/5js8-2ffg) 仿真车辆区间和 [AMS Chicago](https://rosap.ntl.bts.gov/view/dot/32652) 参考路网。不会下载轨迹、改变宣城配置、执行抽样或产出正式训练输入。依赖 CPU2 的 TrafficFlow Python 3.12、NumPy、SciPy、NetworkX、psutil 和 Matplotlib。机器路径仅在命令行传入。参数与参考摘要见 [protocol.json](protocol.json)。

## 从本工作树运行

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=chicago_20261228_01_10
cd "$TRAFFICFLOW_CODE_ROOT"
python -B -u -m dataset.SHRP2 --source /data/tzhang174/SHRP2 --days 01-10 \
  --batch "$TRAFFICFLOW_BATCH_ID" --generation g01 --workers 8 --network auto

# g01 的 AMS 清单缺少导入，g02 复用已核验的原始提取和逐车扫描
python -B -u -m dataset.SHRP2 --source /data/tzhang174/SHRP2 --days 01-10 \
  --batch "$TRAFFICFLOW_BATCH_ID" --generation g02 --workers 8 --network auto --resume --stage network

# 仅补核同版 USDOT 计数和交付。原科学结果及 g02 回执只读
python -B -u -m dataset.SHRP2 --source /data/tzhang174/SHRP2 --days 01-10 \
  --batch "$TRAFFICFLOW_BATCH_ID" --generation g03 --workers 8 --network auto --resume --stage counts --from-generation g02
```

长期运行时用独立 tmux 会话在相同环境和目录启动此命令。读取四根并检查 CPU2 主机、输出盘、工作树与临时盘。多进程每个最多 40 GiB 地址空间，数值库单线程。按剩余内存、可用核数及空间限流，最多八个场景并行。按 CSV 记录数估算每行 640 字节或 gzip 的 48 倍取大，加 16 GiB 余量。CSV 每 25 万条编码一块，所有场景内排序均使用完整的逐字段字典编码，按单场景在内存排序。磁盘编码、绘图缓存及工作文件只写入任务目录。

- 源目录逐个打开 `shrp2_dayNN.csv.gz`。大文件二进制解压至同盘临时文件，检查 gzip EOF、处理前后源摘要、提取流和落盘 SHA-256，按逻辑 CSV 记录计数。只在验收后以硬链接原子发布至 `extracted/dayNN/shrp2_dayNN.csv`。冲突保留旧文件，新内容进入 `review/<摘要>/`，标记待核。逐文件回执为 `verified.json`，汇总为 `extracted/manifest.json`。下载日志、历史快照、同版 USDOT 目录及官方聚合查询是不同证据。
- `--network auto` 优先核对 `network/source.json`、源目录或 network 下的 `SHRP2_Chicago_network.zip`、本地 DAT。也可指定 AMS 目录、官方 ZIP 或 `official`。按 [ZIP DOI](https://doi.org/10.21949/1500856) 的 HTTPS 地址读取 ETag 固定的 206 段。服务器只返回 200 时改用同盘整包缓存。系统及解释器 CA 均启用，限次重试。仅取白名单 DAT 和 networklink 配套文件。原始成员在 `network/{ams,gis}/`，静态表在 `network/static/<版本>/`，由 `network/manifest.json` 指向。
- `--days` 接受 01–25 内的闭区间或逗号列表。扩展时先在仓外备齐指定 gzip，使用新批次，如 `--days 12-15,18 --batch chicago_extension --generation g01`。按场景号精确选取，不查询其他场景的轨迹。天气和需求假设仅对配置里的场景适用。

## 统计口径

按原序保留 11 个字段，车辆只作字符串。原始记录号从 1 起，不含表头。坏行、关键列缺失、空白、非有限值、非整数路网标识、跨场景、负时长、负起点或超过 0.00015 分钟容差的出入时刻隔离，超差和零时长原文仍在 CSV 中。所有能读取的三元组参与路网核对。重复按 11 列原值完全相等计后续副本，保留计数。以一辆车的记录为组，分别比较原序和按进入、退出、记录号排序的相邻对。路径异常车取端点断开、非零时间差、任意正区间重叠或完全重复的并集。前缀最大退出覆盖嵌套区间。重访、立即返回、同刻歧义分别列示。

路段索引按 network.dat 首行的节点数跳过节点块，从路段块第 0 行起建。静态拓扑只依赖终点接起点，转向按 movement.dat 的后继节点核对。模型长度英尺转米，标示速度 mph 转 km/h。坐标候选为 x/百万、−y/百万。实际频率仅存审计档。AMS 不可得时，观测子图明确标为部分结果。

状态数组按 [片, 路段, 通道] 排列。五分钟片为左闭右开，整数 0.1 分钟刻度。前两通道按进、出事件计次数。后两通道逐条枚举 s < 边界 ≤ e 的区间，不由流量差递推。活跃车和路段按与片有正交集或片内零时长事件计去重数。加载初片允许 1 个刻度的延迟，末尾未覆盖整片和无支持片不计有效。完整观察与 1080 分钟内建议区间各自按连续有效段统计 12→1 末片重建数量。宣城按逐秒 FCD 在边界前一秒取占有快照，本入口只有区间，闭合不能验证物理真值。

## 交付与恢复

批次首次尝试 USDOT 同版分组计数。分组查询超时时，优先对目录缓存未列出的场景作单场景计数，最多两个请求并发，前后核对 rowsUpdatedAt。旧代次的查询与失败证据见 recovery_history.json。unusual_ids.csv 按原文定位纯数字、尾部下划线等少见写法，保留其行数和路径异常状态。pairs.json 的 duplicate_detail 含完全相同的连续区间、通道总计和活跃路段。

本批另用系统 CA 和 curl 对 official.json 中的同一分组 URL 延长一次响应时限至 600 秒。只查询 day_id 和 count(*)，范围 01–10。任务目录 official-group/ 中保留查询前后的元数据、HTTP 状态和耗时、返回行数表或错误回执。计数补交可选读这一目录，要求请求已退出。成功响应必须满足 URL、字节数、前后版本、场景集合、已有独立计数和本地行数全部吻合。对官方缓存和聚合表都未包含的场景，再单独请求一次，时限 420 秒。最终缺项在报告列明。

`--stage counts` 以 `--from-generation` 指定的同批已核验结果为准，先比对原回执和清单，再原位复用所有未变动的科学文件。新代次单独生成参数、补核证据、报告和验收回执。只补该代发布或索引时，保持批次与代次不变，使用 `--resume --stage deliver`。

- 控制目录为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/shrp2-<batch>/`。查看 `<generation>.log`、`<generation>.status.json`、各场景和子目录的 `progress.json`。锁只限同批控制器和共享提取目标。退出 0 表示流程完成，2 为部分交付，1 为中断。数据异常与流程成败分列。归档和索引验收后人工审阅并仅提交报告与该批索引。
- CPU2 输出根下 `shrp2/audits/trajectory_network/<batch>/products/report/all/<generation>/` 存参数、日志、计数依据、原位文件引用、QC、报告、总表、图、45 对及重点配对。子目录 NN 的 `audit.json` 汇集异常分母及样例，`diagnostics/*.npy` 以原始行号或行号对定位，`vehicles.csv`、`triples.csv`、`observed_turns.csv`、`turn_join.csv`、`five_minutes.csv` 和 `weather.csv` 提供明细。以 `states.npz` 的固定路序、分钟轴、valid 和 recommended 为准，`intervals.npz` 是路网核验前的观测路段数据。清单不含自身，回执在同批 `receipts/<generation>/verified.json`。引用的输入只原位复核。
- 先查进程、心跳、批次锁和回执。未封存中断用原命令追加 `--resume`，按 CSV 和处理代码指纹复核复用，保留失败目录。已封存的代次只读，原命令追加 `--resume --stage deliver` 仅复核和补交付。原代次受网络影响时可放入上述整理包，改用新代次并加 `--resume --stage network`，复用逐车结果，重做路网、对齐及下游汇总。其他修复用新代次加 `--resume`，仅重算失效部分。报告路径为 `analysis/shrp2/<batch>/report.md`，沿用仓库报告文件名白名单和幂等索引。

## Chicago 训练数据，1000 分钟版

独立入口 `dataset.SHRP2.training` 只生成和验收数据。它使用[固定配置](training/config.json)与上一节已验收的 g03 清单，追到 g02 的 AMS 表和状态。历史审计入口和 1080 分钟建议区间保持原样。源 CSV、网络和回执均只读。运行环境为 CPU2 的 TrafficFlow Python、NumPy、pandas 和 psutil。在仓库根执行，`SHRP2_SOURCE` 指向本机已下载并含 extracted 与 network 的 SHRP2 根。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=chicago_1000_v1
export SHRP2_SOURCE="$(dirname "$TRAFFICFLOW_DATA_ROOT")/SHRP2"
python -B -m dataset.SHRP2.training plan
python -B -u -m dataset.SHRP2.training run --source "$SHRP2_SOURCE"
python -B -m dataset.SHRP2.training status
python -B -u -m dataset.SHRP2.training resume --source "$SHRP2_SOURCE"
python -B -u -m dataset.SHRP2.training verify
```

- 首启用独立 tmux 会话，显式传入上述环境和 TrafficFlow 解释器。计划列出 12 个 dataset、60 组、480 个单元、共享依赖和窗口数。控制根为临时根下的 `trafficflow/tasks/shrp2-chicago_1000_v1`。查看 status.json、execution.jsonl、progress.jsonl、failures 和 batch.lock。单写控制器随 CPU、内存及 I/O 等待动态调度，数值库单线程。可在控制根原子写入 workers.json，例如 `{"windows": 24}`。并发上限仍受实机和可选的 `--workers` 约束。
- 断线先查 PID、心跳、会话和锁。非阻塞批次锁由子进程继承。resume 按依赖和真实文件摘要复用，私有候选区的冲突移到 history。需要重算时可附加 `--stage source --unit day_01`、`--stage draw --unit 42-day_01`、`--stage fit --unit variable_day_p10_p30` 或 `--stage windows --unit variable_day_p10_p30-42-day_01`。其余阶段为 graph、shared、observe、release。省略 unit 表示重算该阶段。实现改动后显式指定受影响阶段，输出摘要变化会传递到依赖项。已验收版本只读，禁止覆盖。verify 独立检查正式数据与 QC 清单。人工复核报告后用 `python -B -m dataset.SHRP2.training deliver` 补记索引，提交由操作者单独完成。
- 正式根由 `data_root.shrp2_training_root()` 解析。先在同盘候选区逐单元读回，矩阵通过后整体改名。正式路径再次校验文件、相对引用和全部场景首中尾窗，最后发布根 verified.json。仅四态或仅辅助 ready 均不足以读取。数据文件清单不含自身和回执。QC 在 CPU2 输出根 `shrp2/audits/training_data/chicago_1000_v1/products/report/all/g01/`，回执为同批 receipts/g01/verified.json。保留可重建的逐车缓存，独立 QC 原件不进 Git。

### 统计与读端

按需求组 A+C 训练、B 验证、E 测试。D 不参与。day_NN 是场景键。每场景保留 200 片，每窗 12 个观测重建第 12 片，起点 0–188。day_index 为 -1，禁止推断星期，day_type 固定为候选工作日 0。4,805 个节点为 AMS 有向路段，邻接只有终点接起点。node_mapping 的 length 为米、speed 为标示速度 m/s。物理版本 shrp2_interval_v1 使用整数六秒刻度，边界左极限与区间事件取自同一张表。

同场景、频率、段号共用 stable_unit，版本 shrp2_chicago_variable_v1。以首次进入按半开段取全局排列的分段前缀，末段截至 60000 秒。按抽中整车路径重新聚合。shrp2_completed_speed_v1 的后两路为退出片内正时长、正有效长度的已完成经过平均 km/h 和经过次数，空格均为零。六秒量化会影响短经过，link_tt 只用于诊断。训练目标用每场景 11–199 片一次，四态输入保留重叠，速度和计数含零且每格一次。输入只拟合本 dataset 训练 seed 42，所有标准差使用总体口径，零方差拒绝发布。小时统计仅保存 0–16，末小时按 8 片加权。十分位并四类使用训练均值稳定排序。

```python
from dataset.SHRP2.training.package import read_scene
batch = read_scene(source="shrp2", dataset_id="variable_1h_p10_p30", observation_key="p10_p30",
                   sampling_seed=42, split="train", scene="day_01",
                   input_type="all_sp_c", target_type="all", indices=[0, 94, 188])
```

输入可取四个单状态、all 或 all_sp_c，目标可取单状态或 all。返回 float32 的 x、x_raw、y、y_raw 与整数时间索引。省略 indices 读取全部 189 窗。旧 reimplementation/common/data 的 sampling_seeds、state_windows 和 MSTT/data 的 dataset、时间编码、统计与分类加载仍有宣城根、物理版本、日历、1406 路及整日假设。后续训练需显式接入本适配器、图与 17 小时统计，调整动态维度和结果身份。sampling_run_results_dir 使用宣城默认值，parse_canonical_run 仅解析路径结构。不得据此推断城市或直接复用模型配置。
