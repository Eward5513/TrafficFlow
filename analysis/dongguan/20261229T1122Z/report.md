# 东莞横沥 UrbanLPR 原件与道路底图核验

ZIP 内有 **20 个按日 Parquet、距离表、车型表和一张 PNG 编号图**。没有可读取道路连接的矢量路网，也没有 SUMO 网络。本机另查的东莞目录与工作树同样未发现现成东莞网。已补取 [Geofabrik 中国 230101 原图](https://download.geofabrik.de/asia/china/china-230101.osm.pbf)，并保留全市及周边衔接道路。34 个监测编号中，**19 个可在底图上确认交叉口，13 个为候选，3、22 两个未定位**。34 处均未取得作者发布或实测的相机坐标。还缺其余 15 处可靠对应、进口道和检测方向、同期信号配时及实际路段事件、存量和需求依据。静态资料已整理，尚不能据此运行仿真。

## 复用入口

批次 `20261229T1122Z` 在 CPU2 原位验收。以下用 R、P、A 表示三个实际目录。

| 目录 | CPU2 绝对路径 | 优先读取 |
|---|---|---|
| R 原件 | `/data/tzhang174/Dongguan/` | `UrbanLPR-Dataset.zip`、`README.md`、`sources/geofabrik/230101/china-230101.osm.pbf` |
| P 整理件 | `/data/tzhang174/TrafficFlow/dongguan/prepared/cef5cd428eaf_20261229T1122Z/` | `UrbanLPR-Dataset/`、`intersections.csv`、`intersection_locations.csv`、`street_name_leads.csv`、`dongguan_buffer.osm.pbf`、`extent.geojson` |
| A 证据 | `/data/tzhang174/TrafficFlow/dongguan/audits/source_preparation/20261229T1122Z/` | `source.json`、`materials.csv`、`members.json`、`daily.csv`、`daily_coverage.csv`、`hourly.csv`、`locations.json`、`roads.json`、`manifest.json`、`receipt.json` |

按原日期读取 P 下的日文件。按字符串 `intersection_id` 联结路口表与定位表，先看 `status`，再查 A 的 `registration/` 下的 `review.csv` 和 `nearby.csv`。需核实名称时再看 `street_evidence.csv`。按[复核说明](../../../dataset/dongguan/README.md)设置本机环境，执行 `python -B -m dataset.dongguan.seal verify` 可重验清单。无需重下、重复解压或重新提取。

## 原件与观测覆盖

沿用已有分支 `exp/mstt-observation-model`，起始 `e0f0cc6b8f0c6035a0a6c134dc0180cb9a09b32f`，工作树干净。先查进程、目录和旧清单，未发现同任务占用。R 原有两份文件，项目资料目录原有一份 `/data/tzhang174/TrafficFlow/dongguan/source.json`，无既有解压件。旧清单原位保留，本批 `previous_source.json` 逐字节相同。另查工作树及用户数据区内相关文件名，范围见 A 下 `search.md`。

[作者发布树](https://huggingface.co/datasets/abin1234/UrbanLPR-Dataset/tree/cef5cd428eaf097e52bb488d0d1b27c4392e171a) 固定为 `cef5cd428eaf097e52bb488d0d1b27c4392e171a`，CC BY 4.0。除 Git 属性外只有以下两件，ZIP 的 LFS 对象摘要一致。两件均在原位复用，旧清单有上次核验时间，没有初次下载时间。

| 原件 | 字节 | SHA-256 |
|---|---:|---|
| UrbanLPR-Dataset.zip | 1,233,167,790 | `423da4819229a3dc98ce93333ba4ce469e756118e8c17d83178b31dbb13133de` |
| README.md | 3,359 | `64f88a9a2dbd40b97dac200263741aef6f834476b4184edc8f04936b7d8a453b` |

中央目录 24 项，1 个目录、23 个普通文件，展开 1,809,829,944 字节。未发现重复、路径穿越、软链接、嵌套包、XML 或地理矢量图层。逐成员读到末尾、核对大小和 SHA-256，最终全包 CRC 复验通过。实际目录 `UrbanLPR-Dataset/` 和 `intersection_map.png` 保持原样。PNG 可解码为 1213 × 913 像素，说明页写的 `_v1.0` 和 JPG 与实物不同。图只给相对位置，距离表没有道路形状和连接信息。

| 指标 | 实读 | 历史核对 |
|---|---:|---|
| 2023-03-01 至 03-20 | 20 日 | 一致 |
| 每日同一组编号 | 34 | 一致 |
| 原始检测行数 | 40,616,159 | 一致 |
| 每日去重车辆数之和 | 2,614,334 车辆日 | 一致 |

- PyArrow 20.0.0 按 131,072 行分批。原字段 `vehicle_id` 为 string，`timestamp` 为 timestamp[ns]，`intersection_id`、`vehicle_type` 为 int64。时间未带时区，Parquet 标注 `isAdjustedToUTC=false`。按原日历分日分小时，未换时区。派生 ID 全作字符串，日内去重只用于车辆日统计。未合并跨日车辆。
- 每日最早 00:00:00，最晚 23:59:59。四列空值、异常日期、小时无法归属均为 0。`days/` 逐日记录源摘要、字段、时间范围、车型和统计。`daily_coverage.csv` 有 680 个日点组合，`hourly.csv` 有 16,320 个点小时，各级加总相符。
- 26 个零记录小时均有源文件。3 月 2 日 25 号 04 时，9 日 2 号 02 至 09 时，13 日 21 号 18 至 23 时，14 日 21 号 00 至 10 时，均含首尾小时。原因未定，未补值。
- `distance.csv` 为带表头的长表，两端列是 `intersection_id`、`intersection_id_y`，值列 `distance/m`。34 × 34 共 1,156 个唯一有序对，无缺项和负值。对角线 34 个全为 0，其余为 211.9103639 至 9485.336939 米。561 对正反完全相等。非零距离不足以证明直连或通行方向。
- 车型源表用 GB18030 可读，另交付 `vehicle_type_mapping_utf8.csv`。字典与记录各有 15 种代码，其中 14 种相交。`27` 有 10 行未映射，`31` 仅在字典，`99` 明列为未识别，共 53,797 行。见 `auxiliary.json`，未替换原码。

## 底图与配时

[论文公开预览](https://www.sciencedirect.com/science/article/abs/pii/S0263224125016987) 的研究区为东莞横沥镇，约 44.67 km²。[横沥镇政府概况](https://www.dg.gov.cn/hengli/gk/hlgk/index.html) 与底图地名点 `739390161` 支持地区判定。CPU2 直连论文网页返回 403。已保存 [出版方 XML](https://api.elsevier.com/content/article/PII:S0263224125016987?httpAccept=text/xml)、[Crossref](https://api.crossref.org/works/10.1016/j.measurement.2025.118339) 和 [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1016/j.measurement.2025.118339) 元数据。XML 根为 `full-text-retrieval-response`，仅有 `coredata`。作者目录和公开检索未找到配套网络、编号坐标或配时表。未获受限全文，无法排除另有非公开资料。

[市自然资源局](https://nr.dg.gov.cn/zfxxgkml/tjxx/zrzygk/content/post_4319843.html) 给出东经 113°31′ 至 114°15′、北纬 22°39′ 至 23°09′。公开范围未说明坐标基准。为覆盖全市和边界衔接，在 WGS84 上各向外扩至少 0.05°，取西、南、东、北 `113.46,22.59,114.31,23.21`。P 下 `extent.geojson` 是提取矩形，Polygon 属性记录来源、原范围、基准说明、缓冲、搜索窗及许可。参考[横沥镇地理范围](https://bkso.baidu.com/item/%E6%A8%AA%E6%B2%A5%E9%95%87/17689) 和[镇域规划草案](https://www.dg.gov.cn/attachment/0/285/285827/4268641.pdf)，另用 `113.90,22.97,114.05,23.09` 窗口作静态对照。窗口含邻镇，规划图不用于认定 2023 年道路状态。

[Geofabrik 历史目录](https://download.geofabrik.de/asia/china/index.html) 的中国 230101 链接可用。文件头复制序号 3564，时间 **2023-01-01T21:21:53Z**，对象最新编辑时间 21:14:04Z。按日期相差 59 至 78 天，观测数据未注明时区。目录未列这份快照的校验值，另查 `.md5` 返回 404。ETag 只锁定传输版本，另验长度、分段摘要、完整解析与本机 SHA-256。© OpenStreetMap contributors，[ODbL 1.0](https://www.openstreetmap.org/copyright)，提取件保留 `OSM_LICENSE.txt`。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| 全国原图 | 991,264,005 | `79fe592c55a24e9bb6c597de4452c01018812d4d633c8dc92bbd2fc285098f6e` |
| 东莞及周边提取件 | 10,044,252 | `23c17ef18d23038358fdbfe18df596be15e8146717e5858dd2c7179d3c06659a` |

使用 Osmium 1.11.1、libosmium 2.15.4。下列命令中的 `CHINA` 指原图，`PART` 指 P 下独占临时文件。实际路径、命令、校验结果和退出码见 `roads.jsonl`。通过后原子发布，不覆盖既有文件。

```
osmium extract -b 113.46,22.59,114.31,23.21 -s smart -S types=restriction,restriction:motorcar,restriction:hgv,multipolygon "$CHINA" -o "$PART"
osmium check-refs "$PART"
```

- 全国原图读出 146,932,095 节点、10,964,156 ways、139,546 relations。东莞提取件有 **1,127,680 节点、114,129 ways、2,441 relations**。其中框内 995,369 节点，因补全原对象另保留框外 132,311 节点。PBF 解码为 `osm` 根的 XML 流逐对象检查，1,311,716 个 way 节点引用全部存在。
- 以提取件实际对象类型和 ID 回查全国图，按完整 OPL 序列比较。1,244,250 个对象顺序、标签、引用和角色一致，双方流 SHA-256 均为 `fc7a4e87964a34b03abe6016c8501c5715260e30467e357beea357cc579af3c5`。见 `object_comparison.json`。
- 469 个转向限制关系均可找到所列成员，但有 103 个缺少 `from/via/to` 中至少一种角色。窗口涉及 6 个限制，其中 4 个缺 `via`。另有 492 个非限制关系不完整，包括跨界路线和边界等。见 `restrictions.json` 和 `roads.json`。未修复，未验证连通性、通行权或可路由性。

下表的道路与属性按 way 计数，信号按节点计数。道路类别集合见 `roads.json` 的 `street_classes`，包括支路和服务道路。横沥窗口按至少一个节点落入计算。属性列是选定类别中显式带该键的数量，`oneway` 含显式否值。

| 范围 | highway | 选定道路 | name | oneway | lanes | maxspeed | turn:lanes | 信号节点 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全提取件 | 68,283 | 59,275 | 18,761 | 29,831 | 9,515 | 960 | 0 | 3,790 |
| 横沥搜索窗 | 2,258 | 2,160 | 156 | 724 | 289 | 6 | 0 | 30 |

信号点可能分设在多个进口。一个点不能代表一套路口控制器。[2019 年借道左转报道](https://idg.timedg.com/p/20850602.html) 和 [2020 年田头村交通组织报道](https://webzdg.sun0769.com/web/news/content/147173) 提供局部变化线索。未取得 2023 年 3 月的相序、放行方向、周期、各相位时长、相位差或分时方案。

## 34 个监测编号与地图的对应

| 判定层级 | 数量 | 编号 |
|---|---:|---|
| 已确认底图交叉口 | 19 | 5、8、9、10、11、13、14、15、16、17、20、21、23、25、28、29、30、31、34 |
| 候选 | 13 | 1、2、4、6、7、12、18、19、24、26、27、32、33 |
| 未定位 | 2 | 3、22 |

三组无重叠，并集等于所有日表、距离表两端和图上的编号集。**已确认只指有充分图形证据的交叉口或分幅节点组**。无法验证每个检测器的杆位、覆盖车道、朝向或相机与停止线的偏移。没有把路口合并为新的道路节点。

1. 先人工读取全部编号和近似点心，再用原图红色连通域求中心，剔除图例和插图。像素左上为零，横向向右、纵向向下。压线的 5、32 另用相对位置复核。5 到 14 和 20 表距约 264、523 米，拟合直线约 266、534 米。32 到 15 表距约 558 米，拟合直线约 545 米。24、25 的遮挡见 `label_readings.csv`。
2. 只用图上蓝色道路与 OSM 街道形状配准，排除各红点周围 22 像素。用栅格互相关初始化，再作抗离群点的仿射拟合，未用过车序列或点对距离参与拟合。经纬度基于 WGS84，局部米制近似及参数见 `registration/fit.json`。原图无实测坐标基准，未套用其他地图坐标系。
3. 留出的 4,361 个近点道路像素至 OSM 道路采样点距离中位数 5.60 米，P90 为 25.27 米，90.58% 在 30 米内。向四方平移 250 米后仅 34.60% 至 41.78% 在 30 米内。各去掉一个象限重拟合时点位最大变化 4.33 米。参与拟合的全图道路像素 P90 仍达 174.90 米。上述指标仅评价图形重合和稳定性，不能作相机测量误差界。
4. 以 150 米内的三岔及以上节点和信号点筛出 125 条供查记录，逐点检查相对位置和路臂形状。已确认要求至少三臂可辨且能唯一判定交叉口，组内最近节点 ≤20 米、各节点 ≤35 米，局部道路残差中位数低于 10 米、至少 80% 在 30 米内，且没有表距短于拟合直线 50 米或以上的冲突。这些是本批保守复核口径。符合数值条件仍需图形证据。
5. `intersection_locations.csv` 每个编号一行。`estimated_lon`、`estimated_lat` 只给出拟合搜索点，`junction_group_mean_lon`、`junction_group_mean_lat` 仅已确认行给出节点组标注中心。`node_hypotheses` 以空格分同组节点、竖线分互斥假设。候选、信号、其余筛查节点、经纬度和原 way 见 `registration/nearby.csv`，逐点局部叠图见同目录的 `alignment_1.png` 至 `alignment_3.png`。34 个搜索点和所有所选节点都在全市框内，搜索点至附近街道折线最大距离 8.14 米。该覆盖检查不能验证未知杆位。

**保留的反例。** 561 对表距和拟合直线距离的 Spearman 相关约 0.972。18 对表距较短，包括 6–7 短 74.6 米、4–24 短 71.5 米、7–11 短 35.1 米。7 号局部仅 47.15% 的道路像素落在 30 米内。12 号弯道有两个不同接入口。1、2 等点附近虽有很近的节点，但图中缺侧臂。3 在 14 东北的双幅路，22 在 23 东南的弯折段，两处 150 米内没有合格节点，均未强配。

路名另按公开镇域外扩范围查 [Overpass](https://overpass-api.de/)。历史查询为 2023-03-10 12:00 UTC，返回 102 条有名 highway way。后期查询返回 626 条，服务器基准时间 2026-12-29 11:41:58 UTC。原查询与响应在 A 下 `sources/names_*.json.json` 和 R 下 `sources/supplement/20261229T1122Z/`。仅在节点 ID 相同、节点位移 ≤20 米且道路实际相接时列入对应期路名栏。1 月及 3 月都只在 2 号候选处发现蓓蕾路。后期有 13 个编号具同节点路名。改按拟合点周围 35 米查找时，共有 29 个编号可找到后期路名线索，两项计数有重叠。例如 3 附近的振兴中路、22 附近的松横路都不能锁定当年检测点。未以新图覆盖旧图。

## 资料边界与验收

`materials.csv` 按已有、补取、缺失、待核实分列 23 项，含证据、适用范围、用途和后续影响。实测的是检测时刻。车辆 ID 可支持日内整车分组，但跨日稳定性、时区和漏检原因未知。道路每 5 分钟流入、流出需要路段边界事件，期初和期末存量需要车辆占用状态或可信初值及连续事件。真实全程路线、未检车辆及全量需求分母均缺。此次未切分行程、推断路径或 OD、标定需求、生成标签。

| 环节 | 完成依据 | 遗留 |
|---|---|---|
| 原件和解压 | 复用 2/2，核验并解压 23/23 | 无缺件 |
| 过车和辅助表 | 20/20 日、34/34 点、3/3 辅助文件复核 | 26 个零记录小时的原因、车型 27、时区和跨日口径 |
| 路网原料 | 1/1 全国图、1/1 全市提取件全解析，14 份新增来源含全国图、目录和辅助资料 | 方向、车道、限速和限制语义待核 |
| 定位 | 34/34 行有依据，确认交叉口 19 | 13 候选、2 未定位，34 处相机精确位置均待核 |
| 配时 | 已检索公开来源和检查信号标签 | 未获得同期方案 |
| CPU2 交付 | 126/126 项两轮清单匹配，4,059,105,188 字节 | 无传输或复验待办 |

2026-12-29 11:54:42 UTC 回执状态 `static_files_verified`。最终路径复读原件、成员及逐日数据，对照全量小时表，复核 PBF 全文件 CRC32、OSM 引用、点位分组。清单以 `/data/tzhang174` 为基准，包含 16 份有效来源、30 份整理件、75 份审计证据、1 份旧清单和 4 份排除的早期响应。清单与回执自身另计。独立 `verify` 重枚举、复算全文件字节数与 SHA-256 并核对回执，退出码 0。已在 CPU2 原位，未重复复制。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `A/manifest.json` | 33,615 | `07a723408a3098b93ca53d18c4ddecf9cdf4725907a83ead92ff9e8e82ee6269` |
| `A/receipt.json` | 2,984 | `4da8b81d549218efd80b57112c1e6d78d777b2b2bab71abe0fc0bb725ec1c3e1` |

## 执行、恢复与代码记录

在 CPU2 的 `/mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-observation-model` 从 Git 根重新设置代码根。数据与输出根均为 `/data/tzhang174/TrafficFlow`，临时根为 `/data/tzhang174/trafficflow-local/tmp`。`/data` 挂载已核实。使用本机 Python 3.12.14 和数据盘临时解包的工具，版本和发行方校验信息见 `search.md`。本机 shell 未提供四个 Git 身份变量，提交进程沿用起始提交的作者和提交者身份并逐次核验，未改 Git 配置。

- 两个初始下载任务因日志时间字段重名失败，修复后重取。全国图单连接缓慢，终止本批该连接，保留同一 ETag 前缀 8,376,320 字节。分段客户端首次证书链校验失败，改用系统 CA 后再取。最多 6 并发、118 个区间，逐段检查 HTTP 206、范围、ETag、长度及摘要，见 `ranges.json` 和 `geofabrik.jsonl`。TLS 校验始终打开。
- 首次 `osmium getid -I` 同时查了跨界引用，额外请求中有 1,246 个对象未找到。保留 `getid_stderr.log`。仅重做比较，使用实际对象带类型 ID 流和 `getid -i -`，未改动原图或选择性删对象。
- Crossref 429 后成功，镇政府跳转页改查正式概况页。Overpass 406 后使用具名学术客户端并声明 JSON，两个查询成功。镇域转载页多次超时，另存镇域范围资料和政府规划草案。四份早期目录、跳转和元数据响应保留为 `excluded_response`。剩余缺口及复核路径见 `search.md`、`materials.csv`。没有等待重做的本批任务。

各阶段在对应实现提交后执行。A 下各阶段 `*.jsonl` 记录进程、启动时钟、时间、代码和结果，清单保存有效执行版本。下表按本地提交顺序排列。

| 实现和修复提交 | 内容 |
|---|---|
| `39cb37bab902c6c23bea01f0376a07c6d07fbaa5` | 锁定版本、暂存与不覆盖发布 |
| `0a4371b1ac93818af7c4d3876c768fae0d8ad9a6` | 修复时间字段冲突后重取目录 |
| `00ef3784394320e5547000acc1aab0d0d7612b21` | 解压、成员清单、逐日分批统计及辅助表 |
| `29e2c68168d18f6ae3810c6d9d1ea651238c02c5` | 同版分段续传，完成全国底图 |
| `386a13db90c319aa897ef2cc19a6ed26c959e79c` | 东莞外扩提取、道路和限制检查 |
| `2a3dafe9a2db61fd73f3d4440b987b8529d5e428` | 补齐出版方元数据，首次原图对象回查 |
| `6469b3cace924917fb5ec5ddbd3cbe20ff925779` | 修正对象选择后全量比对 |
| `c097513c00fbc32ae5485bcdbc917339ef3b01ba` | 原图配准、留出核查和候选证据 |
| `ff1614eb18d71d8b4a101e71cc437618e9df7c24` | 补查公开路名和灯控报道 |
| `8f6a73e0d5b90a328ca64fb4e39d521485cc600f` | 修复 Overpass 请求后保存两期路名 |
| `5855f4fdf830000b095694ead0968be26189a349` | 逐点判读与路名证据联结 |
| `26113aed9b41102edd2ea4f3331442f032b3ba72` | 镇域地理替代资料 |
| `b9d0c18fae93db6a9aeb761a9bc6f8f9bd04524d` | 最终重计、清单与两轮回读 |

仅在 CPU2 用 CPU 做本次静态准备和验收。未占用 GPU，未上传过车记录或关联明细。未运行测试、SUMO、TraCI、建网、路由、仿真或训练程序。脚本与[执行说明](../../../dataset/dongguan/README.md)在仓库，原件和明细留在数据盘。[实验索引](../../EXPERIMENT_INDEX.md)仅新增本批记录。
