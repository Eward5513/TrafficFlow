# Tartu 原件、静态核查与动态仿真

## 按发布路线重新仿真

在 CPU2 交互 Bash 中加载环境，确认位于指定分支的仓库根。只读复用已验收原件和
来源清单。每个新批次指定独立批次号，恢复时保持原值。

```bash
source ~/.bashrc
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261228T1724Z
export TMPDIR="$TRAFFICFLOW_DATA_ROOT/tartu/audits/sumo_fcd/$TRAFFICFLOW_BATCH_ID"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
umask 027
python -B -m dataset.tartu.departures
```

仅用标定包内部的实际发车减去插入延迟作为标签。按整小时留出五折，比较首段自由流、
分组中位数和按时段内原序号保序的计划秒。模型估计首事件到计划秒的总差，
不另扣延迟。校验指标与分组在 `demand/method/`。先按原行程顺序固定可逆编号，
再按计划秒、区间、区间内序号、原行号排序。只有在编号与时段吻合时才用顺序约束，
缺号不补车。末边视为可见目的边，最后 15 分钟仍有记录的行程另标截断风险。
中断后复用通过清单核验的日期，临时目录留作故障证据。

### 运行和接续

```bash
python -B -m dataset.tartu.run_sumo B0
python -B -m dataset.tartu.run_sumo B0 --status
python -B -m dataset.tartu.run_sumo B0 --days 2023_06_01
```

首日推进后自动补位。上面第三行仅用于恢复单日。先查看 `progress.jsonl`、
`runs/运行名/日期/代次/` 的请求、PID、进程开始时钟、心跳、退出码和回执。
控制器或同批工人仍活跃时继续监控。缺完整退出证据且进程已退出时以原参数重入，
沿用已核验结果，未完成日写入新代次。子进程继承日期互斥锁。候选指定独立运行名与
`--revision 版本名`，正式日另加 `--fcd`。所有路径相对日期配置，禁止原地复跑。
发布时在日期锁下核对唯一通过的代次和配套摘要，先前未封存的代次保留在审计目录，
登记在批次清单的 `unsealed_prior_attempts`。整个批次封存后只用 `--status` 查运行状态。
本机 SUMO 1.4 先输出原生 XML 和逐秒 summary，完成后的文件核验与仿真退出分别记录。

## 原件和静态核查

从 CPU2 指定工作树根目录执行，先检查数据盘挂载和四个环境根。原件位于
`data_root().parent / "Tartu"`，来源清单及各批次核查位于
`data_root() / "tartu"`。固定的[作者脚本](https://github.com/novinsh/traffic_forecasting/blob/19fd4ab5b12ddac348ebd1aee3eb687d47231d80/download_data.sh)
或任务原文只提供四个下载地址。不要执行该脚本。标定包取自 [Zenodo v1](https://zenodo.org/records/8125656)。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID="20261228T1600Z"
umask 027
python -B -m dataset.tartu.acquire --links "$LINKS" edgeinfo.csv tartu_edge.csv aggregated.zip data.zip
python -B -m dataset.tartu.acquire calibration_tartu_2023-06-01.zip
python -B -m dataset.tartu.scan
```

每次只指定待核验或缺失项。每文件加锁，完整核验后才发布。已有同名文件只读复核。
下载状态、失败隔离件、ZIP 全成员校验保存于 `audits/network_match/<批次>/acquisition/`。
若服务限流，先遵循其等待提示。不要更换网络绕过限制或用替代路网。

`scan` 仅依赖前四个文件。结果按生成时间写入本批的 `trajectory/`。
`daily.csv`、`summary.json` 给逐日及总量，合计按全集去重。每个日期的
`*_trips.csv.gz` 用去表头后的起始行和长度定位原记录。相同日期和车辆标识须为
一个连续块，跨缓冲区不换趟，发现回跳到之前的标识会停止验收。
`*_edges.csv`、`*_pairs.csv` 保留出现次数、涉及趟数和问题标记。
此阶段只判断表内连通，`sumo_unchecked` 的分子和比例留空，所有分母均为未判定。

若官方标定包确实不可获取，先检查下载记录、服务提示及其他发布入口。
只针对本次四文件的首次部分交付，执行
`python -B -m dataset.tartu.seal "$GENERATION"`，参数取该批 `trajectory/`
下实际通过的子目录名。它复核逐趟行号、次数、逐日与汇总的边和有向对、ZIP 及
CPU2 原件，写入 `source.json` 和本批 `network_status.json`、`manifest.json`、
`receipt.json`。回执的 `partial` 表示仍缺原网，不能据此认定 SUMO 可用。
恢复时保留本批，设置新批次号并只运行上方标定包下载命令。按实际包内配置、
网络和逐车记录接续 XML 核查，另行核验和登记新结果。

## 8125656 v1 恢复核查

补传包已在原件目录时，`acquire` 原位校验并记录复用。新批次指定首次部分交付的
批次号，核对旧清单并保存当时的 `source.json`。仅提取三个输入、附加文件及带有
配置注释的统计输出，保留原始相对路径。其余大文件从 ZIP 流式读取。路线比较用
完整有序路段元组作为键，统计两侧重复次数，未完成车辆另列。

```bash
export TRAFFICFLOW_BATCH_ID=20261228T1600Z_resume
python -B -m dataset.tartu.acquire calibration_tartu_2023-06-01.zip
python -B -m dataset.tartu.calibration 20261228T1600Z
```

`python -B -m dataset.tartu.match "$CALIBRATION"` 的参数为本批 `calibration/`
下实际选定的代次名。结果写入新 `network/` 子目录。先核对唯一的原网成员。
用本机 PROJ 正投影 WKT 后加网络偏移，逐点按路网厘米精度比较有序道路形状。
无显式 shape 时用起终路口连线，另行统计车道中心线偏移。按 XML 的车道索引和
完整 via 车道 ID 递归追踪内部连接，必须到达原指定目标车道。一种转向至少要有
一条完整允许路径。未确认对应关系的车辆保留原车型未知，单列 passenger 条件。
每趟按原始记录重读并复核上批行号、次数与逐日去重覆盖。明细不输出车辆编号。

核对日志和代次后，`python -B -m dataset.tartu.deliver "$NETWORK"` 接受本批
`network/` 下的代次名。入口复核两批依赖、全部原件和提取成员，保留旧批次与
原来源清单的逐字节副本，锁内更新项目来源清单。新回执核验范围包括旧批次的
文件。历史回执中的来源清单摘要可用新清单的 `previous.catalog` 路径查验。
回执验证的是本次核查和证据完整性，车型假设与复现结论另列。

## 已有完整原件时重新核查

使用新的 `TRAFFICFLOW_BATCH_ID`，从现有 `source.json` 读取上一批的
`batch` 作为 `PREVIOUS`，确认该批回执为 `verified`。确认工作树、环境根和
CPU2 数据盘后执行以下步骤。每步检查退出码和日志，代次参数取本批相应目录中
已完成的子目录名。

```bash
umask 027
python -B -m dataset.tartu.acquire --reuse-only edgeinfo.csv tartu_edge.csv aggregated.zip data.zip calibration_tartu_2023-06-01.zip
python -B -m dataset.tartu.scan
python -B -m dataset.tartu.calibration "$PREVIOUS"
python -B -m dataset.tartu.match "$CALIBRATION" --trajectory "$TRAJECTORY"
python -B -m dataset.tartu.deliver "$NETWORK"
```

`--reuse-only` 对缺件报错，禁止联网补取。扫描与标定检查可以独立执行。
标定阶段核对前批回执、原件和成员，保存旧清单。匹配阶段必须使用本批轨迹。
交付时核对两次全量读取的逐趟边界和计数，复算 ZIP、路线频数与逐日合计。
本批清单覆盖原件目录、本批证据与当前来源清单，历史清单按
`previous.catalog` 回溯。原获取时间和本批复用核验时间分别保留。

## 定点路权候选

在批内 `conversions/{roundtrip,priority_stop,traffic_light}` 分别存放原网往返、
小路停车、分相控制的 netconvert 输入、命令、日志、退出码和编译结果。
按各目录 `command.txt` 在新目录原样复现，记录 start.log 的日期、HEAD、
原网 SHA-256 及 exit_code。两个补丁均只指定 8538627061 的节点类型。
`python -B -m dataset.tartu.variant C1` 或 `C2` 比较往返语义，
仅在原网对应元素等于无补丁版本时应用编译器产生的完整元素差异。
要求全部外部车道转向集合相同、via 链完整，禁止直接使用全城重编译网。
以 `run_sumo probe_C1 --revision C1 --fcd --probe-end 29000 --days 2023_06_05`
为模块参数可从午夜重放热点。正式全量使用独立名字并省略 probe 参数。

单点候选在相邻进口回溢。C3、C4 在同一原网上同时处理 330036700 与
8538627061，分别使用 `traffic_light-sync` 的双节点分相与 `allway_stop-both`
的双节点全向停车。C3 的 `sync.tll.xml` 也交由 netconvert 编译。
逐秒检查保护绿无冲突，向中间短边放行时对端出口有绿灯。
午间折返诊断后，C5 用 `traffic_light-clear` 增加双向出口共同清空时段。
`python -B -m dataset.tartu.strategy C6` 在 C3 基础上对三处不足 16 米且
错道重复出现的出口做提前选道对照，C7 的父版为 C5。仅按转向类别赋予车型，
保持原 ID、发车和所有经过边。比较同一父版时可定位这一参数的净影响。

`python -B -m dataset.tartu.reversal C8` 以 C3 为父版，C9 以 C6 为父版。
仅将 223138927#0 与 919352324 之间立即反向经过双向短边的片段改用现有
直行通道，逐趟记录于 `edits`。计为实质改路，保留原始经过道路作参照。

`python -B -m dataset.tartu.approaches C10` 以 C8 为父版。从
`conversions/short` 的 netconvert 结果仅提取三个短出口的限速值。
编译器产生的其他变化全部弃用，语义复核要求恰好六条外部车道限速改变。
这是仿真导向的减速方案，未核实当地标志。

`python -B -m dataset.tartu.entry C11` 在 C8 原速基础上只调整三组入口。
从短边下游合法转向反推唯一可达首车道，多解用 allowed，其他车辆保持 free。
切换前后的类别与 ID 留在 `insertion/`，不改发车计划。

`python -B -m dataset.tartu.weave` 以 C11 为父版生成 C12。将
`conversions/weave` 的双进口分时信号用于 3037609364。保留路口原始外形、
长度和车道属性，新增控制器和两条受控连接，出入口转向不变。

环岛碰撞对照用 `python -B -m dataset.tartu.strategy C13`。以 C12 为父版，
仅对 29394280 进入并沿 27096650 至 30000958 的第三出口路线将 lcAssertive
设为 0.8，增大换道间距。该设置随车贯穿全程，需比较其他地点的副作用。

## 全天配套验收

`python -B -m dataset.tartu.quality B0` 读取本批命名运行，按需加
`--days 2023_06_05`。以原生逐秒 summary 的累计量和控制台结束汇总交叉
核对，单份 console.log 负责事件和车辆归因。1.4 无独立统计 XML、
分钟间隔与未出发 tripinfo 开关。保留原始逐秒 XML，另取 0、60、…、86340 秒，
生成标有来源的统计 XML 和单独的 undeparted.json。传送缓冲中越过终点时
tripinfo 与退出时刻相同，vehroute 和 summary 的到达计入下一步。
车辆已在终点边直接触发传送时，三份输出均在同一步计入，逐车核实这类例外。
未完成行程只检查已离开前缀。所有压缩副本解压核对原文。
配套通过不代表 FCD 已通过。失败记录保存在隔离暂存目录，修复后复用通过日。

## 逐秒验收

`python -B -m dataset.tartu.frames F1` 仅用于完整 FCD 运行，在本批目录
用系统 g++、Expat 与 zlib 编译流式检查器。先检查同次配套，逐日核实
压缩、明文摘要和每帧记录。可加 `--days 2023_06_01` 或限制 `--workers`。
检查每个 ID 的实际在网区间 [depart,arrival)，扣除日志中进入传送缓冲到
重新插入前的秒数。逐条匹配完整 lane ID 及可通行的内部连通链。
1.4 将内部通行更新到上游外部边的 exitTimes，日末在内部车道时可能只记入
第一次离开。允许一秒穿越多条短边。遇到无法解释的差异保留异常时刻和 ID，
拒绝发布。重启时保留同批同日的已校验压缩文件，复用已通过日期。
十日都已生成 request.json 时可加 `--as-ready`，核对原控制器的启动标识，
按日等到仿真封存后即开始读取。不会读取仍在写入的原生文件。

## 发布和查找

以本批次为例，已完成的 CPU2 批次只读。重放应指定新批号并在新目录重建
上游依赖。B0 和筛选版使用 quality 验收，局部重放清单见 queues.py。
最终候选只在新运行名里增加全车 FCD。下例假设 C11 已按 C3、C8 的
依赖生成，所有候选的判定已完成，两个文本变量来自本次交通复核。

```bash
python -B -m dataset.tartu.run_sumo F1 --revision C11 --fcd
python -B -m dataset.tartu.run_sumo F1 --status
python -B -m dataset.tartu.frames F1
python -B -m dataset.tartu.local_safety F1
python -B -m dataset.tartu.paired F1
python -B -m dataset.tartu.queues
python -B -m dataset.tartu.publish_sumo F1 --traffic-quality "${TRAFFIC_VERDICT:?}" --decision "${DECISION:?}"
```

按日恢复保留运行名与参数，加 `--days 2023_06_01`。退出码和日结果、
验收及交付回执分别核实。只有全部检查通过才写入正式目录。使用同盘硬链接
复用文件，切勿在成品目录运行或改写文件。发布后可在已配置的终端查询清单。

完整重跑以同样方式使用 `run_sumo F2 --revision C12 --fcd`，其余验收、
局部复核和发布命令的运行名一并切换为 F2。local_safety 在十个原生日全部
封存后读取，单列四处重点路口及相邻道路低于 0.1 m/s 的持续停车与碰撞快照。
paired 在 B0 和拟交付版本配套验收后运行。从逐车记录重新核对分位数、尾部、
逐小时变化以及两个原热点节点、上游、汇流、入口和其余道路的计数差。
发布前要求两个全量 FCD 版本均完成逐秒与局部安全复核，选用版须有配对记录。

```bash
python -B -c 'import json,os,pathlib; p=pathlib.Path(os.environ["TMPDIR"])/"manifest.json"; m=json.loads(p.read_text()); print(m["official_manifest"],m["FCD_ROOT"],m["NET_FILE"],m["ID_MAP_ROOT"],m["dates"])'
```

## C12/F2 道路节点简化的独立静态审计

仅在 CPU2 的 `exp/mstt-observation-model` 工作树执行。固定读取
`20261228T1724Z_C12_F2_f27a7dc472_be0331760037`、来源清单指向的原网和十日 CSV。
程序只处理 XML、归档及表格。没有仿真、补路、改网或训练入口。新批次另选唯一批号。

```bash
source ~/.bashrc
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261228T1918Z CUDA_VISIBLE_DEVICES=""
export TMPDIR="$TRAFFICFLOW_DATA_ROOT/tartu/audits/network_simplification/$TRAFFICFLOW_BATCH_ID"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
umask 027
python -B -m dataset.tartu.simplify g01
python -B -m dataset.tartu.simplify g01 --verify
```

先核对数据根、挂载与负载。顶层非阻塞锁覆盖控制器和子进程。按
`.g01.*.part/request.json`、`progress.jsonl` 及 `parts/` 内的 PID、开始时钟、日期进度、
失败与回执判断状态。进程退出后重入同一命令即可复用摘要和依赖一致的已封存分片。
未封存目录原样保留。修复时带 `--repair "原因和重算范围"`。已封存的代次永不覆盖，
需重算时用新代次及 `--parent g01`。独立复核用上方末行，逐项重读输入和交付清单。
程序在同一数据盘原子发布，复用仅发生于本批已封存的证据分片。

`g01/evidence/` 下各分片都有独立清单，清单中的 path 指向同批 parts 的原始位置。
`inputs` 给两级回执与实读文件的相对路径、大小和摘要。`network` 是全网结构和几何候选，
`scan_日期` 按原始 CSV 首行定位每趟，与两套完整计划逐项核对。`select/plans.json`
中的 canonical 指向实际验证的同一字典，direct 为同速同车道直连，chain 允许保留
分段属性，rings 与 sites 分别为仅环岛和仅路口，joint 为联合，five 为五处复核。
A 禁止合并 OD 原边，B 允许链中定位，C 增加路口内起终和车道状态。阈值为最长
可用车道米数，空阈值为不限长。每个阈值只计算已选组中短段可贡献的净数，至少留一段
代表一条链。候选几何条件、冲突和拒绝记录见 sites、seams、各 search 和 why 文件。

压缩 JSON 用 Python 的 `json.load(gzip.open(path, "rt", encoding="utf-8"))` 读取。
`graph_方案/graph.json.gz` 中 units 从道路组 R 或路口 J 指向原字符串边，index 反查组和
零基下标。segments 的组/下标对应不含内部连接的车道最长长度累计偏移（米，路口为空）
及车道列表，每项为端口、车道 ID、米、米每秒。anchors 标记原段是否允许本批起、终定位，
定位保留原方向和原位置约定。direct、continuation、region_steps 各行保存两端车道端口、
内部车道序列、连接属性和程序逐相位状态。tables 依次为不换道及显式允许相邻可行车道
换道时的局部可达表，i/o 为到达/离开车道，s/d 为单向起终端口。每条动作附一条见证。
路口多路径用首段、步数和分岔序号记录，不能丢弃重复经过。`equivalence.json` 为独立
解析、区域和全网可达复验。`verify_日期/roundtrip.csv.gz` 的 cohort 0/1 是冻结原始和 F2，
每方案 n、seams、H、visits、crossG、crossH 依次是道路事件、消去接缝、内部化边事件、
穿越和两类跨五分钟片次数。跨片仅用 F2 已知出发及 exitTimes，未观测的时间不补。
`summary` 汇总各分片，`quality.json`、`manifest.json` 和 `receipt.json` 在代次根。

本批最终代次为 `g02`，接续命令为 `python -B -m dataset.tartu.simplify g02 --parent g01`，
复核用 `python -B -m dataset.tartu.simplify g02 --verify`。它复用 g01 已封存的同批分片。
`evidence/limits/checks.json` 给冲突分量内枚举结果及第二套全网验证。后者只暴露
各条道路首末车道端口、路口动作表和 OD 虚拟端口，链中接续预先编成表。
`方案_0.json.gz` 和 `方案_1.json.gz` 的 chain_tables 分别为不换道和条件换道的
源端口到目的端口列表。大写 S/D 表示车道上的起终端口，i/o 表示入段与离段。
`方案_components.json.gz` 保存分量内无冲突子集、权重、各顺序的每次变动和重算的进出口。
这个下界仅对本批候选、剔除和接触规则有效。

## C12/F2 物理重建

在 CPU2 指定工作树按上方方式加载环境，重设代码根，指定**新**批次和对应的
`TMPDIR="$TRAFFICFLOW_DATA_ROOT/tartu/audits/sumo_fcd/$TRAFFICFLOW_BATCH_ID"`，
关闭 GPU 和多线程数学库。执行 `python -B -m dataset.tartu.rebuild init`。
先绑定三层历史回执、完整复核 F2 成品，再复制网络、refined、身份和估计计划。
`source/plain` 保存未打补丁的导出、编译命令及车道长度普查。
`python -B -m dataset.tartu.rebuild reference` 用同一逐帧检查器复算历史 FCD 道路覆盖和停车。
所有入口复用通过摘要的封存阶段，失败目录留证，恢复沿用原批次。

同一模块的 `freeze --revision R3` 从复制件完成清短边和整链两轮物理编译，
每次实际编译后扫描全部外边车道。R3 是示例修订名，复现历史代码须检出对应提交。
`physical/修订` 保存 PlainXML、每轮编译、合并和信号依据，`variants/修订` 只使用该版
明确指定的网和十份新路线。每个通行方向检查内部链、请求冲突、端点位置和首车道。
`checks` 中保留按 ID 的位移、路程与自由流变化，账本记录日界残片，原 ID 资料仍在来源版。
相同修订可先用 `probe --revision R3 --days 2023_06_05 --until 32000` 从午夜检查，
再用 `screen --revision R3` 全天筛查。局部 FCD 含合并路口及其相邻道路。
`final --revision R3` 和 `frames --revision R3` 分别运行全量仿真和验收，
不传日期默认覆盖十日。修订、执行提交、命令和所有输入必须一致才能恢复原命名运行。

完整批次以同一提交执行 `python -B -m dataset.tartu.rebuild final --revision R8`，
先自动编译、冻结，再从首日实际推进补齐十日。全部日期已启动后可并行执行
`python -B -m dataset.tartu.frames full_R8 --as-ready`，按日等待封存，做配套、
原生逐秒和 gzip 核验。也可在十日完成后执行 `python -B -m dataset.tartu.rebuild frames --revision R8`。
两者只需一种。随后执行 `python -B -m dataset.tartu.rebuild compare --revision R8`，
检查 `diagnostics/` 和 `comparison/full_R8/` 的拒绝原因、极值、同车及同断面对比。
共享方案变动必须换修订名再跑十日。确认选定后执行
`python -B -m dataset.tartu.release_rebuild full_R8 --verdict '交通质量结论' --decision '选择理由'`，
在同盘暂存新网、显式路线、相对配置、身份表及十日原生配套，独立回读后以不覆盖方式发布，
对成品和审计树分别出具清单与回执。发布中断时保留原件，用同参数恢复。

消费新版直接使用成品清单中的 `FCD_ROOT`、`NET_FILE`、`ROUTE_ROOT` 与 `CONFIG_ROOT`。
复跑须复制 network、trip_data/refined、fcd_configs 到独立新根，创建空的 fcd_data/日期，
从新根执行 `sumo -c fcd_configs/日期.sumocfg`。原件有硬链接，禁止在成品或封存目录写入。
