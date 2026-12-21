# 信号周期边界复算说明

## 身份和时钟

- plan.json 记录代码 SHA、运行环境、日期、资源和任务依赖，inputs.json 记录版本、路径、大小、采样与预测来源。
  `files.sha256` 中 all_sp_c 是历史窗口清单的哈希，提取时对实际窗口逐个核对，expected_sha256 在冻结动作时核对。
  时段按 UTC 标注运行时间，仿真按日内秒。日期以正式日历 arranged_rest 为准。
- mapping.json 的 edges 是字符串路序，ids 是其唯一受控子集的下标。lanes 顺序为车道下标，
  edge 为道路下标，stop_line 为 geometry 终点，纵向距离是车道 length 减 FCD 前端 pos。
  connections 保存可见方向候选和 linkIndex。base/peak 是每程序从相位零开始逐秒灯色，
  r、y、g 表示全候选一致，否则 ?。unique_direction 要求唯一受控连接。未利用未来转向。
  programs 为 M 图原始记录。summary.color_conflicts 列明与还原文件不同的位置。
  控制器 34180200000215 的 0 号连接位于 34180200629_0 右转直行共享车道，两程序第 2、6 相位
  （从 0 起）有 G/r 分歧。时长与连接相同，这些秒的该车道灯色置 ?，不推断红灯或绿灯。
  当日 qc 的 direction_unique 除以 controlled_seconds 即方向可用快照率。
- clock.npz 的 fr 每行依次为槽、受控路列、起秒、止秒、物理周期下标、秒数、左截、右截。
  fr 按槽、受控列、起秒排序，左闭右开。cy 每行为受控列、有效起止、程序自然起点、标准周期秒数、
  program、完整标志。程序 1 在 [54900,75000) 对 WAUT 路口有效，按全局时钟运行。
  同路同 cy 只计一次。switches.csv 给出切换前中后三秒。状态由静态逻辑复原，未采集逐秒实灯日志。

## 日明细

detail/YYYY_MM_DD/ 下所有数组均可用 numpy.load 读取。下标从 0 开始。日块前缀为频率_日期_采样。
无预热裁切的数组 288 槽，评分或预测数组只取 11 到 287。全网矩阵为槽 × 1406，
受控向量为槽优先、ids 次序展平。事件表按字段 × 事件存储。车距单位为 cm。

- physical.npz 为隔离评分端。Y 是全网正式流入，y 是 fr 的真实进入。
  entries 各行依次为本次进入秒、车道、成员位掩码、车型（客 0 货 1），列号就是日内进入键。
  训练日位顺序为 30min、1h、2h、day 各 seed 42，其他日期每频依次放 42–46。
  一个实际重入有单独键。按 lane 找路、按时刻找片段，全数及第 g 位为 1 的数分别重算 y 和 x。
  stops 为采样并集停车段，行依次为进入键、lane、证据秒、此刻距线、已连续静止秒数、末证据秒、
  是否再次停车、此前换道、进入是否早于窗。只用窗末前已发生的部分，末秒不作推理特征。
  每键首次证据秒若在进入窗内，则归入进入片段 s，同片段再计 same。
  witnesses 各行为秒、lane、采样队尾进入键、隐藏进入键、抽样位号、位标记。每秒每车道以最远采样停车车为锚，
  向前逐辆检查同一停车队列，间距非正、超过 14 m 或非有效排队即断开。未抽中且本窗进入的键取并集。
  标记 1 是首次纳入，2 是两车均在本片段进入的严格并集首次纳入，3 为两者。按位分别去重。
  同车在同一窗内进入另一条路或离开后重入时重置两套去重记录，换道及跨周期停留则沿用。
  按（进入键，抽样位）核对严格集合为宽口径子集，日级 qc.json 的 queue.orphans 必须为 0。
- visible.npz 的 X 是全网真实采样流入（与原始 partial CSV 完全一致）。其他字段与 fr 对齐，
  x 为采样进入，seen、parked 为出现、排队的去重采样车辆，starts 为可见停车段开始次数，
  seenCycle、parkedCycle 只在该物理周期首次出现的片段计入。s、same 口径见上。
  有效停车要求同车道连续至少 3 秒速度 ≤0.30 m/s、当前同向候选全红、距线 0–200 m。
  slow 为 0.30–2 m/s 开区间快照，other 为其余稳定静止快照。through 要求实际观察到下一车道、
  最后一次在距线 30 m 内、轨迹连续且未达到稳定停车。release 为见到绿灯离开，clear 还要求先前排过队。
  这只是消散线索。old 为窗前进入，carry 为更早周期进入，censored 为窗末仍在路上，exited 为已见退出，
  changed 为换道次数，repeat 为再次停车，red、green、postGreen 为红、绿及排队后绿灯仍停快照。
  records 为车辆秒，unique 为方向唯一的车辆秒。速度 0 的有效记录计入分母。
- far、front 为最远可见队列的采样尾、首距线，tailTime、tailLane、tailCar 标出该快照。
  gap 为没有可见中间车的最大相邻采样静止间距。farOK 为合格的最大单车距线，subtract 为其前采样车数。
  排除可见旧车、移动阻挡、已换道或缺帧，且需本窗入路前同车道已有可见绿灯通过（首窗空网除外）。
  pairOK 为两个本窗新进入、静止顺序和进入顺序一致、连续、无已知换道且不超过 90 m 的最大相邻车距。
  farTime/Lane/Car 和 pairTime/Lane/A/B 记录相应时刻、车道和进入键，无证据以 OK 为零判定。
  why 为候选拒绝位并集，1 有旧车，2 阻挡或换道缺帧，4 缺清空线索，8 双车顺序或连续性等条件失败。
  noPair 为只有一个采样停车锚的车道秒，parkedOld 为停车旧车。tailCar、farCar、pairA 和 pairB
  这些进入键在 score.npz 隔离保存，只用于事后定位。
- geometry.npz 的 farRaw=max(0,ceil((farOK−前余量)/h))，farNet 再减 subtract 截零，
  pairNet=max(0,ceil(pairOK/h)−1)。同一路窗只取一个最大补量 G，同值优先早片段，再优先双车。
  pick 为 0 弃用、1 单车、2 双车，merged 表示有正候选被合并，reject 同 why。
  车头间距基于训练全量同秒同车道相邻稳定停车车 5–14 m，取经验 99 分位和货车名义间距 9.6 m 的较大值。
  最前车 0–10 m 估计余量 95 分位。training.npz 及每日 spacing 的 hist 为按 cm 分布，
  六行依次为前后车型 00、01、10、11 及首车 0、1，lane 为逐车道支持数。训练 20 个物理日各一次。
- 无后缀日块 NPZ 为受控窗特征，K、fullK、hit、miss 分别为片段数、完整数、命中数、连续空段最大值，
  maxX、minSec、hitSec 为最大采样进入、最短段秒、命中段总秒。vehicles 取片段停车车辆数的最大值。
  score.npz 的 first、last 为最后采样进入所在秒之前全量加同秒采样、加同秒全量的两个序位，
  hidden、strictHidden 是 witnesses 的两个首次计数。coverage.npz 含评分窗 oracle 与全部 288 槽覆盖。
  oracle_ 前缀为下界，评估用 max(B,L)。hit、stop、same 对 x、s、same 大于零的段补齐 y−x，
  all_hit 和 loaded 对全段命中、全部有来车段命中的窗补齐。rank_lo/hi 与 queue/queue_same 分别为序位和队列并集。
- frozen.npz 只在评分期存在，T/A 是旧批 E/A 原值。各 L、U、level 是受控 288 槽，动作 B_ 或 H_ 为
  277 槽的 +1 抬高、−1 压低、0 不变。B=max(X,T)，H=max(X,T+(X+0.9A−T)/3)，计算转 FP64。
  只用 L 取 max，只用 U 取 min，双边先 max 再 min，未受控保持输入。几何没有上界。
  每点误差为 |Y−P|，收益为动作前减动作后。位置增量用 motion 双边作为输入。
  tables/ 各频每层表列为分箱码、样本数、日期数、Q05、Q95、达标。用训练 20 日 seed 42 评分槽的 M=Y−X，
  经验序位 ceil(qn)，至少 100 点和 5 天。层 0–9 为 global、X、context、local、cycle_coarse、cycle、
  motion_coarse、motion、position_coarse、position，各臂从 3、5、7、9 逐级倒退，无停车跳过 8–9。
  具体分箱见实现 bounds.bins 和 parameters.json，tier 为训练日道路均值四分档，距线切点 15、40、80 m。

## 表格

- network、methods、daily、dates、seed、frequency 为全网、子集、日块、按日、五抽样和频率。
  先每频每 seed 计量，再等权平均。全网块大小相同，分组为实际样本加权。sd 是样本标准差。
  before/after、low/high、bias（预测减真值）为总量，2 表示修正后，mean 后缀为对应分母均值。
  moved 为触发，right 为方向正确，improved、damaged、tie 为严格改善、损害和持平（含 no_action）。
  saved 减 harm 等于 net，contribution 以全网分母计。wrong_cost 是方向错误代价，overshoot_cost 是方向对但越界的代价。
  valid_win、cross_win/bad/tie 区分触发后是否越过真值。loo 为整日删除范围。
- bounds 为有限区间违约、条件违约、越界幅度、有效未动、覆盖与宽度，几何上界缺失记 infinite。
  fallback 是各层使用率。opportunity 给出抬升数、越过输入的量与剩余低估。strata 为受控分层，
  errors 切点 2、5、10，T20 为 T≥20，trim 为左截加两倍右截。Yzero、errors 只作事后解释。
  各频 roads 保留受控路贡献，concentration 统计道路集中度。examples 给出实际取舍和冲突案例。
- windows 表按 K 报告每段命中、只命中部分段和零命中。enough 是 X≥K，只对采样进入是必要条件。
  active 分母剔除真实全空窗，all_loaded、partial、none 只看实际有车段。K=0 不计算覆盖率。
  coverage 表区分真实有无来车、0/1/多辆和漏车。*_class 为 0 无片段、1 全空、2 每段命中、
  3 全部有车段命中、4 部分、5 全漏，_T20 的 9 为 T<20。_complete 限完整周期。
  *_hits、*_miss、*_run 为命中、有车未中、最长连续无证据。*_all 直接判断非空片段集合是否全命中。
  periods、period_totals、stability 分别为逐种子、合计和同键跨种子满足数。fragments 为 288 槽含截断，
  window 为 288 槽内完整周期，hour、day、test 限整周期。periods.npz 为道路 × 时段 × 字段，
  依次为周期数、命中、首串、末串、最长串、末下标、最长串起止秒。fragments 仅提供总数、命中及最长串和起止。
- residuals 中 group 按 T 档、X 档、tier、小时档依次以 7、4、5 为进位，等切点入上档，
  upper 表示距线 ≥40 m 或 G>0。idle 为 B 的 motion 与 position 都没有动作。matched.csv 按两期共同格等权。
- artifact_manifest.json 按相对路径列明每件原件大小和 SHA-256。若有 parts，按数组顺序逐片核对字节和
  SHA-256 后二进制拼接，再检查原件长度和 SHA-256。原始 FCD、ID 名单、训练窗口和权重均不进仓库。
