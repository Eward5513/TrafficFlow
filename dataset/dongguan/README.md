# 东莞 UrbanLPR 原始资料

仅在 CPU2 的观测建模分支进行静态整理。原件目录为 `data_root().parent / "Dongguan"`，
旧 `data_root()/dongguan/source.json` 保持原状。批次目录为
`dongguan/audits/source_preparation/$TRAFFICFLOW_BATCH_ID`，整理目录为
`dongguan/prepared/cef5cd428eaf_$TRAFFICFLOW_BATCH_ID`。静态阶段不运行仿真、路由或训练。下方另列独立仿真入口。

在工作树根加载本机交互环境后设置代码根。需要 Python 3.12、Pillow、NumPy、SciPy、
PyArrow 和 Osmium CLI。本批在数据盘临时目录单独解包 Ubuntu osmium-tool 1.11.1-1build2
和 PyPI pyarrow 20.0.0 CPython 3.12 manylinux_2_28 x86_64，使用发行方 SHA-256 核验。
将 `$TMPDIR/osm/usr/bin` 加到 PATH，`$TMPDIR/arrow` 加到 PYTHONPATH。
新批次更换批次号，恢复保持原值。

```bash
umask 027
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261229T1122Z
export TMPDIR="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/dongguan-$TRAFFICFLOW_BATCH_ID"
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export PATH="$TMPDIR/osm/usr/bin:$PATH" PYTHONPATH="$TMPDIR/arrow"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OSMIUM_POOL_THREADS=4
python -B -m dataset.dongguan.acquire references
python -B -m dataset.dongguan.acquire geofabrik
```

先查批次事件日志、进程启动时钟、锁和已发布清单。相同阶段互斥。重入只接受同内容文件，
保留失败记录。参考页按批次留存，逐项查看 `references.jsonl`，网络不可达时仍可核验本地包。
全国图按 HTTPS 目录、固定 ETag、长度和可用的源站摘要核查，同一批次的隐藏分片
支持断点续传。完整解析后原子发布并回读。若版本变化或分片损坏，保留原件和旧批次，
查明原因后在独立批次重新获取。底图由 [Geofabrik](https://download.geofabrik.de/asia/china/index.html)
提供，© OpenStreetMap contributors，[ODbL 1.0](https://www.openstreetmap.org/copyright)。

## 核对原件与过车表

```bash
python -B -m dataset.dongguan.observations unpack
python -B -m dataset.dongguan.observations summarize
```

仅处理 `source.json` 和固定摘要同时匹配的原件，旧清单逐字节保存在本批。
完整读取每个 ZIP 成员并复核 CRC 和解压件 SHA-256。中断后同命令重入，原名文件只读比对。
`days/` 内每份统计绑定对应 Parquet。按源时间日历直接分日和小时，时区为空时不转换，
只在单日内对车辆 ID 去重计数。源表不变。保留 GB18030 可解码的车型表，另供 UTF-8 副本。
缺文件阻止全量汇总，已读文件中没有记录的时段才写 0。检查未分配小时、日期偏差、
空值和车型覆盖后再使用汇总。距离表两端均按原 ID 取值，不能据此确定直连。

慢连接续传保留同一批次、同一 ETag 的前缀。其余范围按 8 MiB 分段，最多 6 个并发，
在 `$TMPDIR/geofabrik-*` 内保存独立分片。仅接受 HTTPS 的 206 响应，并逐段检查
ETag、Content-Range 和长度。中断后先核对进程、原前缀与分片记录，再重入
`acquire geofabrik`。在原位按序补齐并核对各段摘要，不替换已有原件。

## 全市静态底图

在全国快照完整验收后执行 `python -B -m dataset.dongguan.roads`。本批使用 CPU2
系统 CA，与本机 curl 一致。按市自然资源局公布的经纬度极值向外加至少 0.05°，
在原图 WGS84 上用 Osmium smart 提取，补全整条 way 的节点和相关 restriction 成员。
不改变 OSM 属性。精确命令、工具版本和退出码见 `roads.jsonl`，边界及出处见
`extent.geojson`。重新进入只核查已存在的文件。按 XML 流核对所有 way 节点、限制关系
成员及角色，其余跨界关系的不完整情况另列。道路数按带 highway 标签的 way 及选定
道路类别分别计数，不代表道路条数或通行权。为静态定位保留横沥及周边矩形的道路
引用和窗口内点坐标，窗口不是镇界。完整数据由 `dongguan_buffer.osm.pbf` 提供。

`python -B -m dataset.dongguan.compare` 按提取件的全部对象 ID 回查全国图，
比对两侧有序 OPL 对象条数和整流 SHA-256，包含属性和关系角色。角色缺失需单列，
与成员引用指向不存在的对象分开。保留原始限制，不作修正。

## 编号图静态对照

先按作者原 PNG 人工记录编号、近似点心和遮挡情况到本批 `label_readings.csv`
（intersection_id、x_hint、y_hint、reading，左上角为零，横右纵下）。
执行 `python -B -m dataset.dongguan.register`，用红色连通域核实点心和一一对应，
只以图上蓝色道路和横沥窗口内 OSM 道路进行图形配准。排除所有标记周围 22 px，
用道路栅格互相关初始化，再用逐步降低离群点权重的仿射拟合。保留近点道路留出误差、
平移对照及去掉各象限后的变化。图上采样、OSM 折线与投影点重新绘制于本批
`registration/alignment_*.png`。局部米制坐标仅用于核对几何，拟合残差与稳定性均
不代表真实定位精度。距离表只对照相对几何。150 m 内的三岔及以上节点、信号点列表
用作人工核查范围，不能自动认定对应关系。没有读取单车记录。

路名和灯控资料另用 `python -B -m dataset.dongguan.references`。只按公开镇域外扩框
取有名道路，2023 年 3 月和后期标签分开，只作对照。另查地方交通报道与镇域范围。
无过车记录、编号图、拟合点或 OSM 节点上传。访问失败或正文不可读时查看
`supplement.jsonl`，不得从改造消息推定当月配时。

复核原图和分区叠图，在本批 `registration/review.csv` 按编号填入
`intersection_id,status,nodes,reason`。同一候选组的节点用空格，互斥假设用竖线，
未定位留空。两期路名已下载时执行 `python -B -m dataset.dongguan.locate`。
`intersection_locations.csv` 中已确认限于底图交叉口。要求有可辨认的三臂或更多、
形状和相对位置唯一，另检查最近组内点 ≤20 m、组内各点 ≤35 m、近点蓝线残差中位数
<10 m、至少八成在 30 m 内、无表距比拟合直线短 50 m 及以上的矛盾。这些是本批
人工复核的保守筛选条件，不能自动升级候选。节点均值仅用于地图标注，不修改拓扑。
`estimated_*` 仅为像素拟合搜索点。`registration/nearby.csv` 逐节点留存坐标和方位，
`street_evidence.csv` 保存 35 m 内街道或锚点关联道路。路名栏仅列与所选节点同 ID
且节点位移不超过 20 m 的相接道路名称，空白代表无该项证据。后期标签不能回填历史。

若镇域转载页不可取，`python -B -m dataset.dongguan.references geography` 可单独
补取镇域规划草案和经纬范围出处作交叉核对。规划图仅用于地理参照。保存成功须有
`sources/` 下的对应记录，未取得原件的检索摘要见批次核查说明。

## 最终回读和恢复

将人工查找记录写入批次 `search.md`，按 category、item、scope、evidence、use、
next_stage 填写 UTF-8 的 `materials.csv`。确认前序日志已结束，范围、来源和逐点
决定已审阅，执行以下两个命令。

```bash
python -B -m dataset.dongguan.seal seal
python -B -m dataset.dongguan.seal verify
```

第一步复读原件与成员、分批重算每天的检测统计、对照辅助表和定位记录，复核
两份 PBF 和底图引用。整理件 `street_name_leads.csv` 另列拟合点周围 35 m 内
有名称的道路，仅为线索，关联方式见审计目录 `registration/street_evidence.csv`。
批次 `source.json` 引用旧清单和每份采用的原件。传输失败留下的隐藏响应单列为
`excluded_response`。清单相对路径以其 base 为准，覆盖本批全部原件、整理件及
审计证据，自身由回执绑定。临时工具和续传缓存不作交付。第二步从最终路径重新
枚举、读全文件、核对字节及摘要，再核对回执。已写清单后阶段入口冻结，若仅缺
回执，重入第一步会复核原清单并完成回执。若校验冲突，保留证据并排查，修正另开批次。

## 横沥三月独立日仿真

运行环境为 CPU2 交互 Bash 和上面的临时工具。数据使用 CC BY 4.0 UrbanLPR
（Qi、Rao、Wu，Measurement 118339），道路 © OpenStreetMap contributors，ODbL 1.0。
来源始终为 `20261229T1122Z`，不得将新批号传给静态整理入口。
从工作树根启动，以下批号用于本批恢复，新实验另取未使用的 UTC 批号。

```bash
umask 027
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261229T1254Z
old="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/dongguan-20261229T1122Z"
export PATH="$old/osm/usr/bin:$PATH" PYTHONPATH="$old/arrow:$SUMO_HOME/tools"
export TMPDIR="$TRAFFICFLOW_DATA_ROOT/dongguan/audits/sumo_fcd/$TRAFFICFLOW_BATCH_ID"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OSMIUM_POOL_THREADS=4 PYTHONHASHSEED=42
python -B -m dataset.dongguan.streets R1
```

`batch.py` 在新批次下记录工具、输入、任务清单和进度。用 `progress.jsonl`、
各 try 的 request、子进程开始时钟、退出记录和清单恢复。每阶段只复用重新计算摘要
一致的封存目录。新尝试单独编号。路网阶段从 PBF 提取研究框和完整 way，记录
局部米制投影。保留相连的地面道路，省略独立快速过境系统、停车场和非机动车专用路。
有向分幅用原方向，26 号附近缺标环岛按逆时针、南侧接入处理。按连接关系合并
复合口和短边，不以空间近邻跨层连路。PlainXML 每轮重编后十进制普查外部车道。
`geometry.json` 中 gate 是推断断面，沿路切口只分段。底图路口证据等级保持原值。

### 首日行程

用 `python -B -m dataset.dongguan.demand R2` 先编译 R2 并只恢复 3 月 6 日。
PyArrow 按源日内时刻、字符串匿名车和原行索引排序。groups 是受控目录里的原车键，
ledger 按源行记录日内组、观测点、原码、时间、处置、观测块和行程。visits 保存首末
抓拍秒和路线中的进口下标。相同地点在 210 秒以内先作为一次通过的抓拍或停留，
更久的按本地停留或可能回程分段。异点按距离和时间分段，未能贯通时保留可靠前缀，
在下一个实测点重新恢复。按方向、表距、附加过点、耗时和换道条件联合选择连续路径。
单点局部通行按本日已恢复的同点、同小时、同车类转向分配，样本不足逐层回退。
首末段外推限于局部路臂，发车时刻仅由首个观测和进口行程估算。未识别或未映射的
行保留原码，按同车已辨明的众数、再按占主导的小客车回退。原始配对与恢复统计分开。

### 控制与筛查

`python -B -m dataset.dongguan.simulate R3` 以 3 月 6 日逐小时转向负荷和编译网的
请求冲突矩阵分配保护绿，4 秒黄灯、2 秒清空。重读全部内部链和绿灯。需要 SciPy
的 milp、NetworkX 和 SUMO 1.4.0。此入口仅按午夜空网运行首日无 FCD 全天筛查。
正式配置另开目录。仿真与恢复进程持批次和日期锁，日志在各次尝试下。共享方案
更改须另开修订。既有路线和网引用只读，禁止从原件目录重放。

### 冻结需求后的路口修改

R3 在 `a3971d409` 建立首日需求估计图，首轮运行用 `ed633ff80`。此后
`python -B -m dataset.dongguan.simulate build R4` 独占本批建设锁和首日计划锁，
只制作另一修订，去掉 build 执行该修订的首日筛查。任何新批次先在上述建图提交
制作 R3 的 streets 和首日 demand 再接续。原批次只核验既有封存件。
所有日期均用同一个清短后的估计图恢复观测块、路臂、身份和发车秒，再以
`turns.py` 中的实际进口车道重编后的连接重新选车道、适配新增渠化段和首末位置。
只把正式网外边写入成品，不需要运行时转换。逐趟变动见 changes.csv.gz。
`check_fcd.cpp` 面向已对齐的日内身份表和车型，联读原始与压缩 XML。依赖 g++、
Expat 和 zlib。所有产物均在数据盘。

R5 在 24 号去掉收缩后同端同形的重复出口，复核下游接收道，专门处理 6、11、17
号的转向冲突。相邻相位都许可的流向可连续通行，其余流向仍有黄灯和清空时间。
首日从 0 开始的局部诊断可在修订号后传结束秒，只有日期为 6 号的筛查接受截窗。
`python -B -m dataset.dongguan.diagnose R3` 读取首个封存的全天筛查，核对
源索引、行程、发车到达、逐秒汇总和实际驶离序列。按进口外边驶离时刻（包含
内部连接耗时）对应同趟的观测序号，过滤传送段和相邻的同号断面。方向按推断进口，
分母用观测块，按实际时刻分箱，另留抓拍数和未对应模拟通过数。原始无记录小时在站点
及方向表保留且误差留空，等级表汇总全部站点。排队定位用 exitTimes 的边及其
内部连接占用区间和实际配时估计，并非逐秒实测排队。正式日另核对逐秒车辆集合。

### 正式控制、恢复与发布

R6 给两个长时间让行的 T 形交叉口分配保护相位。新修订沿用 R3 同版估计图和
首日实跑参照。以下命令中的 REV 应取实际修订，BUNDLE 取日志 bundle 指向的
相对路径，从本批审计根开始。需同一环境，除前述依赖还需要 GNU/Linux flock、
renameat2、libexpat、zlib、Python 3.12 及以上。所有生成文件、进度及锁在数据盘。

```bash
python -B -m dataset.dongguan.simulate build "$REV"
python -B -m dataset.dongguan.simulate "$REV" 36000
python -B -m dataset.dongguan.deliver "$REV"
python -B -m dataset.dongguan.summarize "$BUNDLE"
python -B -m dataset.dongguan.publish "$BUNDLE"
```

build 和局部诊断可按需执行。deliver 先读 R3 全天参照，正式运行 3 月 6 日。
SUMO 1.4 每日单线程，固定 42，普通等待阈值 600 秒，高速额外阈值 0。
信号内置于唯一正式网，车型内置于每日路线。控制台与逐秒 summary 派生统计，
计划与 tripinfo 作差列未发。出发到到达采用左闭右开区间，同秒跨边按
exitTimes 推进，未完成只核对已行驶前缀。传送事件只取控制台，按同次
summary 和 tripinfo 纠正缓冲到达的计数时刻。按车核对 XML 全帧与 gzip
所有成员，保留步前空网及 299 至 86399 每隔 300 秒的帧计数。

首日当天完整性、路网和需求指纹、逐秒核对、异常与观测一致性都要通过。
admission 绑定所有回执，自动派发其余日期。各自从本日 parquet 开始，计划和
仿真分阶段封存。子进程继承控制锁，SUMO 和逐帧解析器另持日期锁。断线先查
progress、dispatch、sumo.json、进程开始时钟和输出增长，存活时等待。
退出后同环境重发同一入口，逐项核实摘要复用，未封存尝试另开目录。修正共用物理
方案必须换修订，重新取得首日放行。只修正核验或发布可复用同身份的正式输出。
核验有疑问会保留审查原因，禁止直接改动回执。

summarize 只聚合完整的 20 日清单。逐日原件和全部比较留在受控目录。
发布前审查事件、尾部和同口径流量。publish 在同盘暂存，按清单回读相对依赖，
不覆盖已有版本。发布后再次核对所有文件，最后生成独立的审计清单与回执。
使用成品重放时先复制网络、配置与路线到独立可写目录，建立对应 fcd_data 日期目录，
从副本根用 `sumo -c fcd_configs/D.sumocfg`。严禁在硬链接原件上直接重跑。

R7 合并 26 号环岛北口约 13 米的相邻出入口连接段。东侧转出和环行转出分别
进入辅助接收车道及两条主车道，断面后恢复底图两车道。若 SUMO 1.4 在未完成的
回环行程中将边列表截在当前边首次出现处，需同时验证冻结前缀、首次出现下标
和 exitTimes 指向的再次出现下标。各核验版本用完整解析依赖指纹分开。

汇总读取已绑定验收的原生文件，对每条急刹和碰撞警告回查位置、邻车与相位，
保留长等待和插入延迟超过 600 秒的行程。对同日原车分组复查不同趟的仿真时间
交叠。行程独立进入仿真，不能假设同一分组的多趟构成一段连续的实测轨迹。
多点绕行用去掉首末接入段的路线长除以相邻监测点累计表距，含路口连接。
站点和置信等级的原始总量包含未分配的冲突行，这些行不强行分配推断方向。

R8 取消 26 号南侧外道横穿相邻出口的环行连接，保留双道驶出、内侧继续环行。
另调整八个交叉口的配时。17 号把每天约 16 时 30 分至 20 时 30 分的
完整周期改为错开放行，避免左转排队堵至上游。144 秒周期按全天顺序写入网内，
其他时段保留原分配。15、23、30、34 号错开部分共用出口的对向左右转，15、23 号
另加待转清空时间。依据全期插车及队列诊断重分配 10、20、21 号绿灯时间。
改变前的恢复需求和峰小时估计保留，所有日期使用同一份程序。
逐帧解析器还把原生自北顺时针航向与所在车道线段的有向切线比较，超过 90 度
单列回查，弯道车身方向可能与当前局部切线不同。重复同点段先合并，单点
内部几何没有独立切线，仍核对内部转向链、位置、速度和时序。

R9 针对 R8 中连续三个周五的 23 至 1 方向晚峰旅行时间长尾，以及 10 号早峰
插入等待，对两处增加按整周期切换的分时方案。23 至 1 中间的无编号灯控口
4830358348 晚峰分进口放行，直左共用车道同放，对向右转与同出口左转错开。
10 号早峰增加短进口的直行时间，分离同出口的两组转向。两个控制器均保留
其余时段配时，4 秒黄灯、2 秒清空与相位冲突复核仍适用。工作日和周末同网，
逐趟计划沿用同一冻结账本，逐日重新编译路线并验收。

完整性通过的两批结果可用
`python -B -m dataset.dongguan.contrast "$OLD_BUNDLE" "$BUNDLE"`
逐趟、逐观测比较。两项参数相对本批审计根。用于发布前比较 R8 与 R9 时，
原始账本、冻结计划和身份表须相同，按观测序号及同向进口配对。过点误差变化只取
两次都有对应过点的观测，旅行时间和距离变化只取两次均已到达的行程。仅一版
覆盖的数量、所有趟的发车延迟变化和各进口分日统计另存。成品复验同时检查
每个日期的执行提交、退出秒数、288 个边界及对应日期的完整验收记录。
对有向切线差超过 90 度的记录按实际车长复算跨车道的车头车尾航向。
同车同向比较还保留 23→1 和 28→20 的晚峰分布和两个版本的全网逐秒待发、停车及在途分布。
总表中某置信等级只要含有缺报站点小时，该等级的相应小时和五分钟误差就留空。
全树复验把各次封存的相对路径、文件大小和摘要与最后一次通读所得值逐项比较。
