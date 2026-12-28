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
