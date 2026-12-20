# 观测模型审计字段与复算

## 统计对象

键为 freq（30min、1h、2h、day）、state（inflow、outflow、accumulation_start、accumulation_end）、scope（all、train、validation、test）、axis（all288 或 target277）、weight（Y、one、Y2）。日期取 split 清单。全日每路 0–287，末步对照 11–287，每日均为 300 秒格，1406 路。每频每通道未排零前分别 11,742,912 和 11,294,398 格。四种状态分别计量。进出为直接事件，存量为边界前一秒快照，首格期初为空。守恒残差 end−start−inflow+outflow 只记录。

发车组 g 的名单取随机排列前 n_g=floor(N_g p_g) 辆。若 Y_ig 为各组贡献，局部比例条件期望为 Σ_g (n_g/N_g)Y_ig/Y_i。一次抽样保留整车轨迹。单次观测含噪声，同车跨路跨时相关。

给定全量 Y 和日程，假设 m=5 个 sampling seed 为独立同分布的重抽样。每频、日、时片、状态、种子先用全部道路求 R=ΣX/ΣY。只在 Y>0 定义 P=X/Y，保留 X=0。D=P−R，C=X−RY。全城空时片不参与分解。全城加权均值为零只检验中心化。R 与 P 共享本路观测，其协方差保留在 D 中。

- b=mean(D)，N=Var(D,ddof=1)，H=b²−N/m，T=mean(D²)=H+N，均沿种子轴。E[b²]=E[D]²+Var(D)/m。用不同种子对的平均乘积与平均差平方的一半核对 H 和 N。H 保留符号。
- W、TH、TN、TT、TB 依次为 Σw、ΣwH、ΣwN、ΣwT、Σwb²。有效格上 w 为 Y、1 或 Y²。valid 为有效格数，zero_y 为零分母格数，exposure 为 ΣY。days、roads 是有有效格的不同日期、道路数，slots 是选中的日期时片数，含全城空片。
- CSV 的 H、N、T 为对应加权和除 W，单位比例²。H_pct、N_pct、naive_pct 为 TH、TN、TB 各除 TT 乘 100，correction_pp 为未校正减校正后的百分点。*_overall_pct 是组内分量和除相同统计范围的总体 TT 乘 100。RMS 为 *_rms_pp，取均值平方根乘 100。Y2 的 *_count2 直接取分量和除有效格数，等价于对 C 等权分解，*_count_rms 单位为计数。
- Y 权重下 raw_sum=ΣY Var(P)，common_sum=Σ时片(Σ路Y) Var(R)，均为种子间样本方差。raw_sum=TN+common_sum。raw、N、common 分别除 W。alternate_total=TH+raw_sum，alternate_H_pct 和 alternate_raw_pct 改用此分母。
- NA 表示不适用、无支持（no_valid）、占比分母为零（zero_TT）、无有效重抽样或负均值不取根。差值缺共同支持或分母为零见 reason。表中不限制百分比在 0–100 之内。
- *_lo、*_hi、*_n 为整日配对 bootstrap 的 2.5%、97.5% 分位与有效重复数。用独立种子 20261220，按 all、train、validation、test 顺序各抽 2000 次，四频四通道共享分区内重数。区间未作多重比较校正。十个种子对只用于恒等式。

## tables/ 文件

| 文件（默认 CSV） | 附加键与口径 |
|---|---|
| summary、dates、leave_date | 总表含分区。date 日行分别以 all 和所属分区为总体。leave_date 的 omitted 为删除日期，Y 权重 |
| spatial | U 为范围内道路均值，V 为道路日均值减 U，L 为格子减道路日均值。TH_U 等为加权和，H_U 等除 W，U_pct 等以总 TT 为分母。inflow 另有区间 |
| roads、road_groups | 字符串 edge_id、train_mean（20 个训练日含零格的平均 inflow）、group。零单列，正值按线性插值分位点分 low ≤ q50、middle ≤ q90、high > q90，并列归低侧。assigned_roads 含无有效格道路 |
| flow_bins、hours、concentration | 瞬时正 Y 档 1、2、3–4、5–9、10–19、20–49、≥50，零格见 summary.zero_y。hour 从 0 起。concentration 为最高档减其余，分别对道路组和单格档计算 |
| schedule、city.csv.gz | segment 从 0 起，[start,stop) 为格号，exposure 为段内全量 inflow。city 每种子每格记录 city_x、city_y、R、p、段内 position、delta=p_new−p_old、R_minus_p、aligned_lag=sign(delta)×(R−p)。首段无 delta，empty_city 无 R |
| events、positions、bands、early | relative 为相对格号，0 是新段第一格。events 取 −2 至 5，邻近事件可复用格子。positions 到本段结束。direction 为 up/down/flat/first 或汇总 all，jump 为绝对跳幅百分点 [0,2)、[2,5)、[5,10] 或 all。各汇总层不能相加。bands 为互斥首段和切换后分钟档，early 合并前两格 |
| controls、control_days | clock 指定取哪套首段长度。day 取同钟点和全天。control_days 按日种子列首组 eligible、selected 和 realized，city_rate 为切片总 X/总 Y，gap 为其与 realized 的差，H_pct_five 为五种子当日切片占比，center_max 为该任务零和最大绝对误差 |
| paired、boundary_differences | 左减右，百分比差单位 pp。main 为六组 inflow 频率差，early 为同跳幅前两格，control_通道 为同钟点首段对 day，jump 此时标时钟。边界差见 contrast，pre 指切换前两格。均先重算两侧分量与占比 |
| leave_seed | inflow 主口径留一种子，m=4。omitted 标删去的种子，original_* 为五种子原值，change_* 为留一减原值 |
| intervals | 主表、时空、对照和配对比较的区间索引。source 为表名，row 从 1 起不含表头，field 为字段。其他切片区间直接在各表中 |

## details/ 与清单

每个 <freq>_<date>.npz 不使用 pickle。key、signature、edge_ids、states、seeds、fields 标明身份与顺序。以下 K=四状态，A=两时间轴，J=三权重（均按上文顺序），I=道路，S=种子 42–46，F=[W,TH,TN,TT,TB,valid,exposure]。

- road[K,A,J,I,F] 按路日保存。对日期和道路求和可复算 total[K,A,J,F] 及主表。slot[K,288,F] 为 Y 权重完整截面。noise[K,288,2] 为 raw_sum、common_sum。city_x[K,S,288] 为全城分子。valid_bits[K,288,176] 用大端位序沿末轴解包并取前 1406 位。
- sum_d[K,A,I,S] 为 Σ时片 YD。within[K,A,I,4] 为 L 的 ΣY[H,N,T,b²]。这些二阶量与 road 和 sum_d 足以重算三项。以 Y 权重的 W 除入 sum_d 得道路日均值，先按日重数加总分子分母再除得 U。对两种均值分别做种子校正并按暴露汇总，前者减后者得 V 的二阶分量，另直接按日均值减 U 核对原样本。L 按重数累加。零暴露道路跳过。
- flow[7,F]、flow_roads[7,I] 为 inflow 全日各档分量及道路支持，omit[S,F] 为留一种子的重算。draws.npz 每个 scope 的行是日期重数，列按 run_manifest 的 dates（all）或 splits 对应顺序。
- run_manifest.json 记录源码、根目录、频率与种子、任务签名、输入（相对 training_data_3s）、可选证据、资源、分片收据和残差。QC.json 中 max_scaled 是逐项绝对误差除以 5e−12 + 2e−12 × 尺度后的最大值，限 1。尺度取两侧绝对值的较大者，涉及抵消时也纳入对应总二阶量或绝对残差和。整数逐值检查。统计异常与技术 PASS 分列。
- manifest.json 不含自身。按每个原文件 parts 顺序逐字节拼接并核对 size、sha256。单片上限 90,000,000 字节。
