# STAEformer 直接预测下一片全网交通状态

## 5%–15%

| 波动间隔 | 主轮 | 验证 Inflow MAE | 测试 Inflow MAE ± 标准差 | 测试 Inflow RMSE | 测试 WAPE |
|---|---:|---:|---:|---:|---:|
| 30min | 32 | 2.454416 | 2.626314 ± 0.006278 | 4.920943 | 21.75057% |
| 1h | 32 | 2.448553 | 2.674869 ± 0.007446 | 5.029157 | 22.15270% |
| 2h | 47 | 2.507143 | 2.649525 ± 0.012681 | 4.959653 | 21.94280% |
| day | 21 | 2.490452 | 2.842471 ± 0.008507 | 5.283441 | 23.54073% |
| 四频等权均值 | — | 2.475141 | 2.698295 ± 0.007209 | 5.048299 | 22.34670% |

## 5%–35%

| 波动间隔 | 主轮 | 验证 Inflow MAE | 测试 Inflow MAE ± 标准差 | 测试 Inflow RMSE | 测试 WAPE |
|---|---:|---:|---:|---:|---:|
| 30min | 40 | 2.477922 | 2.685948 ± 0.013568 | 5.043242 | 22.24445% |
| 1h | 44 | 2.453285 | 2.636313 ± 0.011408 | 4.939115 | 21.83338% |
| 2h | 48 | 2.506457 | 2.612113 ± 0.006397 | 4.874083 | 21.63296% |
| day | 21 | 2.585668 | 3.244964 ± 0.008178 | 6.229653 | 26.87410% |
| 四频等权均值 | — | 2.505833 | 2.794835 ± 0.007005 | 5.271523 | 23.14622% |

## 结果解读

5%–15% 的最低和最高测试流入 MAE 分别出现在 30min 和 day，相差 0.216156。前者在 5/5 个采样上最低。采样标准差范围为 0.006278–0.012681，2h 波动最大。

5%–35% 的最低和最高测试流入 MAE 分别出现在 2h 和 day，相差 0.632851。前者在 5/5 个采样上最低。采样标准差范围为 0.006397–0.013568，30min 波动最大。

上界从 15% 提至 35% 后，四频平均测试 MAE 变化 +0.096540，配对四频均值的采样标准差变化 -0.000204。按表中频率顺序，各频 MAE 变化为 +0.059634、-0.038556、-0.037411、+0.402494。

流入和流出按辆/道路/5 分钟计，存量按辆/道路计。全网包含零流量点，保留负预测。每个采样分别计算绝对误差均值、均方误差平方根和 WAPE（绝对误差总和除以真值绝对值总和再乘 100%）。五采样等权，四频等权。末行先按同一采样号汇总四频，再对五个均值求样本标准差（ddof=1）。每组只初始化一次，标准差只反映评估车辆抽样变化。一个月和一个模型种子不足以推断其他月份或初始化的表现。

## 设计和复核

批次 `staeh1_20261227T0358_606982a69`，分支 `exp/mstt-baseline`，起始实现 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`。GPU3 按物理卡独立训练，读取生产批次 `timeeh1_20261226T1616_55ff3d21a` 的 `xuancheng26/training_data_3s/forecast_h1/base_h1/v1_timeeh1_20261226T1616_55ff3d21a/`。八套 independent_fcd_v1，原序 1,406 条道路，1,160 个数据集、采样和日期组合，共 320,160 窗。2023 年 4 月 1–21 日去掉 9 日训练，22–25 日验证，26–30 日测试。每采样分别 5,520、1,104、1,380 窗。

每天 276 窗，从 0–11 → 12 到 275–286 → 287。原包第 s 行保留完整 12 片部分观测，直接读取已对齐的 H1 第 s 行。全量标签逐格等于同日 full_raw 第 s+12 片和原包第 s+1 行。六通道为流入、流出、期初和期末存量、平均速度及速度观测计数。按数据集冻结输入和共享目标尺度标准化。历史 TOD 和星期（周一为 0）各加入一次。三层时间和三层空间注意力、80 维自适应嵌入和混合投影直接输出下一片四态。

模型、训练采样、时段计划和尺度拟合种子均为 42。各组从头拟合，Adam 初始学习率 0.001、权重衰减 0.0005，MultiStepLR 在 15、30、50 轮乘 0.1，批量 6，四态原量纲 Huber（δ=1），无裁剪。最多 300 轮，五采样四态验证 MAE 连续 20 轮无改善即停。主轮取已训练轮中五采样验证流入 MAE 最低的最早轮。下表轮次从 1 开始，原件从 0 开始。主权重重载并通过验证复核后才做测试。

## 运行与选轮

| 数据集 | 总轮 | 主轮 | 原生轮 | 拟合小时（含逐轮验证） | 终评秒 | 峰值显存 GiB | 停止原因 |
|---|---:|---:|---:|---:|---:|---:|---|
| variable_30min_p5_p15 | 52 | 32 | 32 | 4.688 | 213.4 | 16.271 | native_patience |
| variable_1h_p5_p15 | 58 | 32 | 38 | 5.674 | 225.8 | 16.271 | native_patience |
| variable_2h_p5_p15 | 67 | 47 | 47 | 5.858 | 211.2 | 16.271 | native_patience |
| variable_day_p5_p15 | 41 | 21 | 21 | 3.822 | 223.7 | 16.271 | native_patience |
| variable_30min_p5_p35 | 58 | 40 | 38 | 5.387 | 218.2 | 16.271 | native_patience |
| variable_1h_p5_p35 | 68 | 44 | 48 | 5.947 | 219.1 | 16.271 | native_patience |
| variable_2h_p5_p35 | 68 | 48 | 48 | 6.272 | 200.6 | 16.271 | native_patience |
| variable_day_p5_p35 | 41 | 21 | 21 | 3.550 | 208.0 | 16.271 | native_patience |

独立回读 40 份验证和 40 份测试预测，每份分别覆盖 1,552,224 和 1,940,280 个流入点。逐日标签、日期、源行、种子、归一化、权重和两条选轮曲线均通过。float64 逐格复算与原生值的最大差异 7.10542736e-15，位置 `variable_30min_p5_p15/validation/mean/inflow_wape`，阈值为严格小于 2e-5。

## 各采样原量纲指标

| 数据集 | 划分 | 采样 | 流入 MAE | 流入 RMSE | 流入 WAPE | 流出 MAE | 期初 MAE | 期末 MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| variable_30min_p5_p15 | validation | 42 | 2.453152 | 4.625288 | 21.61727% | 2.451166 | 0.773181 | 0.889437 |
| variable_30min_p5_p15 | validation | 43 | 2.453024 | 4.623044 | 21.61615% | 2.450397 | 0.773459 | 0.888124 |
| variable_30min_p5_p15 | validation | 44 | 2.451860 | 4.625079 | 21.60589% | 2.449318 | 0.774369 | 0.888967 |
| variable_30min_p5_p15 | validation | 45 | 2.453501 | 4.627735 | 21.62036% | 2.450705 | 0.773596 | 0.888948 |
| variable_30min_p5_p15 | validation | 46 | 2.460542 | 4.640039 | 21.68239% | 2.457776 | 0.774372 | 0.888954 |
| variable_30min_p5_p15 | test | 42 | 2.623570 | 4.907916 | 21.72785% | 2.622023 | 0.810014 | 0.924479 |
| variable_30min_p5_p15 | test | 43 | 2.617108 | 4.901026 | 21.67433% | 2.615988 | 0.810429 | 0.925509 |
| variable_30min_p5_p15 | test | 44 | 2.629439 | 4.930148 | 21.77645% | 2.626826 | 0.809100 | 0.924920 |
| variable_30min_p5_p15 | test | 45 | 2.633614 | 4.941367 | 21.81103% | 2.630496 | 0.810002 | 0.926266 |
| variable_30min_p5_p15 | test | 46 | 2.627840 | 4.924261 | 21.76321% | 2.625864 | 0.809890 | 0.924745 |
| variable_1h_p5_p15 | validation | 42 | 2.447800 | 4.618594 | 21.57011% | 2.448913 | 0.782619 | 0.898172 |
| variable_1h_p5_p15 | validation | 43 | 2.443896 | 4.612012 | 21.53572% | 2.444539 | 0.782851 | 0.897175 |
| variable_1h_p5_p15 | validation | 44 | 2.444326 | 4.614212 | 21.53950% | 2.444738 | 0.783502 | 0.897338 |
| variable_1h_p5_p15 | validation | 45 | 2.452529 | 4.626237 | 21.61178% | 2.452092 | 0.783139 | 0.897344 |
| variable_1h_p5_p15 | validation | 46 | 2.454212 | 4.635135 | 21.62662% | 2.454285 | 0.784151 | 0.897857 |
| variable_1h_p5_p15 | test | 42 | 2.665268 | 5.007361 | 22.07318% | 2.668691 | 0.822332 | 0.935493 |
| variable_1h_p5_p15 | test | 43 | 2.675362 | 5.030382 | 22.15678% | 2.679772 | 0.823049 | 0.936689 |
| variable_1h_p5_p15 | test | 44 | 2.672293 | 5.014565 | 22.13136% | 2.675044 | 0.820598 | 0.935550 |
| variable_1h_p5_p15 | test | 45 | 2.685930 | 5.051795 | 22.24430% | 2.688155 | 0.821335 | 0.936785 |
| variable_1h_p5_p15 | test | 46 | 2.675494 | 5.041683 | 22.15787% | 2.679148 | 0.821835 | 0.935235 |
| variable_2h_p5_p15 | validation | 42 | 2.506022 | 4.811525 | 22.08317% | 2.515775 | 0.808427 | 0.926182 |
| variable_2h_p5_p15 | validation | 43 | 2.506907 | 4.797712 | 22.09097% | 2.515422 | 0.807653 | 0.925058 |
| variable_2h_p5_p15 | validation | 44 | 2.499246 | 4.771369 | 22.02346% | 2.508731 | 0.808992 | 0.925536 |
| variable_2h_p5_p15 | validation | 45 | 2.505538 | 4.784614 | 22.07891% | 2.513819 | 0.807977 | 0.925189 |
| variable_2h_p5_p15 | validation | 46 | 2.518001 | 4.807874 | 22.18873% | 2.528862 | 0.810279 | 0.926037 |
| variable_2h_p5_p15 | test | 42 | 2.628987 | 4.911355 | 21.77271% | 2.630994 | 0.824083 | 0.957825 |
| variable_2h_p5_p15 | test | 43 | 2.651588 | 4.976116 | 21.95989% | 2.653482 | 0.823655 | 0.958460 |
| variable_2h_p5_p15 | test | 44 | 2.663968 | 4.982835 | 22.06242% | 2.664706 | 0.823113 | 0.957988 |
| variable_2h_p5_p15 | test | 45 | 2.652019 | 4.964828 | 21.96345% | 2.653106 | 0.822692 | 0.958522 |
| variable_2h_p5_p15 | test | 46 | 2.651061 | 4.963132 | 21.95552% | 2.653433 | 0.822886 | 0.957032 |
| variable_day_p5_p15 | validation | 42 | 2.498799 | 4.675861 | 22.01952% | 2.503415 | 0.795283 | 0.898365 |
| variable_day_p5_p15 | validation | 43 | 2.483750 | 4.634431 | 21.88691% | 2.487972 | 0.794607 | 0.897913 |
| variable_day_p5_p15 | validation | 44 | 2.493043 | 4.667852 | 21.96880% | 2.498177 | 0.797080 | 0.898590 |
| variable_day_p5_p15 | validation | 45 | 2.484140 | 4.641433 | 21.89034% | 2.489235 | 0.794935 | 0.897317 |
| variable_day_p5_p15 | validation | 46 | 2.492529 | 4.656666 | 21.96427% | 2.497039 | 0.796198 | 0.898424 |
| variable_day_p5_p15 | test | 42 | 2.830379 | 5.259897 | 23.44059% | 2.828751 | 0.820354 | 0.937877 |
| variable_day_p5_p15 | test | 43 | 2.839028 | 5.267329 | 23.51222% | 2.838565 | 0.821192 | 0.938738 |
| variable_day_p5_p15 | test | 44 | 2.853294 | 5.306651 | 23.63037% | 2.851817 | 0.820794 | 0.938504 |
| variable_day_p5_p15 | test | 45 | 2.843560 | 5.287055 | 23.54976% | 2.842077 | 0.820014 | 0.938361 |
| variable_day_p5_p15 | test | 46 | 2.846092 | 5.296272 | 23.57072% | 2.845132 | 0.821068 | 0.938093 |
| variable_30min_p5_p35 | validation | 42 | 2.484221 | 4.691507 | 21.89106% | 2.453892 | 0.684943 | 0.869938 |
| variable_30min_p5_p35 | validation | 43 | 2.487820 | 4.700681 | 21.92277% | 2.457564 | 0.686544 | 0.869725 |
| variable_30min_p5_p35 | validation | 44 | 2.467578 | 4.650646 | 21.74440% | 2.438762 | 0.685481 | 0.867797 |
| variable_30min_p5_p35 | validation | 45 | 2.468490 | 4.642882 | 21.75243% | 2.438498 | 0.684406 | 0.868111 |
| variable_30min_p5_p35 | validation | 46 | 2.481501 | 4.682369 | 21.86709% | 2.449878 | 0.686080 | 0.869422 |
| variable_30min_p5_p35 | test | 42 | 2.684883 | 5.040007 | 22.23563% | 2.653527 | 0.719150 | 0.907084 |
| variable_30min_p5_p35 | test | 43 | 2.667764 | 4.997620 | 22.09385% | 2.636409 | 0.717899 | 0.906711 |
| variable_30min_p5_p35 | test | 44 | 2.681278 | 5.038119 | 22.20577% | 2.649728 | 0.717525 | 0.906389 |
| variable_30min_p5_p35 | test | 45 | 2.704860 | 5.078737 | 22.40107% | 2.673224 | 0.718307 | 0.908000 |
| variable_30min_p5_p35 | test | 46 | 2.690957 | 5.061727 | 22.28593% | 2.660060 | 0.718731 | 0.906960 |
| variable_1h_p5_p35 | validation | 42 | 2.453799 | 4.625503 | 21.62298% | 2.428269 | 0.697553 | 0.882297 |
| variable_1h_p5_p35 | validation | 43 | 2.457429 | 4.643273 | 21.65497% | 2.432493 | 0.698646 | 0.882185 |
| variable_1h_p5_p35 | validation | 44 | 2.445477 | 4.617084 | 21.54964% | 2.422289 | 0.698460 | 0.881436 |
| variable_1h_p5_p35 | validation | 45 | 2.460583 | 4.646068 | 21.68276% | 2.435840 | 0.698869 | 0.882453 |
| variable_1h_p5_p35 | validation | 46 | 2.449136 | 4.607384 | 21.58189% | 2.424921 | 0.698807 | 0.881349 |
| variable_1h_p5_p35 | test | 42 | 2.624682 | 4.911461 | 21.73705% | 2.602580 | 0.731705 | 0.917740 |
| variable_1h_p5_p35 | test | 43 | 2.631335 | 4.933562 | 21.79215% | 2.609705 | 0.732702 | 0.918426 |
| variable_1h_p5_p35 | test | 44 | 2.654497 | 4.970920 | 21.98397% | 2.630553 | 0.731840 | 0.918805 |
| variable_1h_p5_p35 | test | 45 | 2.639309 | 4.953694 | 21.85819% | 2.616995 | 0.731074 | 0.918620 |
| variable_1h_p5_p35 | test | 46 | 2.631743 | 4.925939 | 21.79553% | 2.610034 | 0.731620 | 0.917450 |
| variable_2h_p5_p35 | validation | 42 | 2.505635 | 4.837517 | 22.07976% | 2.485553 | 0.718867 | 0.891259 |
| variable_2h_p5_p35 | validation | 43 | 2.514638 | 4.846645 | 22.15909% | 2.495293 | 0.719627 | 0.891253 |
| variable_2h_p5_p35 | validation | 44 | 2.493037 | 4.789387 | 21.96874% | 2.474707 | 0.719030 | 0.890431 |
| variable_2h_p5_p35 | validation | 45 | 2.508985 | 4.847207 | 22.10928% | 2.488609 | 0.719233 | 0.890578 |
| variable_2h_p5_p35 | validation | 46 | 2.509988 | 4.850889 | 22.11812% | 2.490901 | 0.720470 | 0.891472 |
| variable_2h_p5_p35 | test | 42 | 2.604583 | 4.855331 | 21.57060% | 2.570807 | 0.702616 | 0.909313 |
| variable_2h_p5_p35 | test | 43 | 2.613909 | 4.883676 | 21.64784% | 2.582379 | 0.704061 | 0.910900 |
| variable_2h_p5_p35 | test | 44 | 2.611849 | 4.872242 | 21.63077% | 2.578884 | 0.702630 | 0.910516 |
| variable_2h_p5_p35 | test | 45 | 2.621659 | 4.894797 | 21.71202% | 2.589151 | 0.702902 | 0.910000 |
| variable_2h_p5_p35 | test | 46 | 2.608567 | 4.864367 | 21.60359% | 2.576154 | 0.703158 | 0.909851 |
| variable_day_p5_p35 | validation | 42 | 2.589127 | 4.868127 | 22.81550% | 2.566367 | 0.712990 | 0.880584 |
| variable_day_p5_p35 | validation | 43 | 2.580731 | 4.854748 | 22.74151% | 2.556467 | 0.713624 | 0.880608 |
| variable_day_p5_p35 | validation | 44 | 2.591045 | 4.884082 | 22.83239% | 2.567843 | 0.714980 | 0.880735 |
| variable_day_p5_p35 | validation | 45 | 2.578315 | 4.851980 | 22.72022% | 2.554504 | 0.713003 | 0.880402 |
| variable_day_p5_p35 | validation | 46 | 2.589122 | 4.869369 | 22.81545% | 2.565686 | 0.713623 | 0.880516 |
| variable_day_p5_p35 | test | 42 | 3.232834 | 6.203571 | 26.77364% | 3.200984 | 0.735827 | 0.931863 |
| variable_day_p5_p35 | test | 43 | 3.244268 | 6.214997 | 26.86833% | 3.212153 | 0.737255 | 0.932993 |
| variable_day_p5_p35 | test | 44 | 3.255804 | 6.261484 | 26.96388% | 3.223159 | 0.737130 | 0.933197 |
| variable_day_p5_p35 | test | 45 | 3.245500 | 6.229060 | 26.87853% | 3.213253 | 0.735982 | 0.933134 |
| variable_day_p5_p35 | test | 46 | 3.246414 | 6.239155 | 26.88611% | 3.215651 | 0.736727 | 0.932347 |

## TimeE 同采样对照

只列同版、同任务且已验收的交集。差值为 STAEformer 减 TimeE 的流入 MAE。TimeE 使用 100 轮、训练/评估批量 16/32、AdamW、预热及余弦计划，监督投影后四态 MAE 加 0.5 倍投影前 MAE。两者按同一五采样验证流入 MAE 选轮，训练规则不同。

| 数据集 | TimeE 运行 | 划分 | 采样 | STAEformer | TimeE | 差值 |
|---|---|---|---:|---:|---:|---:|
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | validation | 42 | 2.453152 | 2.294363 | +0.158788 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | validation | 43 | 2.453024 | 2.281238 | +0.171786 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | validation | 44 | 2.451860 | 2.285285 | +0.166575 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | validation | 45 | 2.453501 | 2.293720 | +0.159782 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | validation | 46 | 2.460542 | 2.303790 | +0.156751 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | test | 42 | 2.623570 | 2.638364 | -0.014793 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | test | 43 | 2.617108 | 2.639174 | -0.022066 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | test | 44 | 2.629439 | 2.631364 | -0.001926 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | test | 45 | 2.633614 | 2.650191 | -0.016577 |
| variable_30min_p5_p15 | timeeh1_20261226T1616_55ff3d21a_30min | test | 46 | 2.627840 | 2.636145 | -0.008305 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | validation | 42 | 2.447800 | 2.248859 | +0.198941 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | validation | 43 | 2.443896 | 2.250978 | +0.192918 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | validation | 44 | 2.444326 | 2.248850 | +0.195476 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | validation | 45 | 2.452529 | 2.240099 | +0.212430 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | validation | 46 | 2.454212 | 2.257786 | +0.196426 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | test | 42 | 2.665268 | 2.594655 | +0.070613 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | test | 43 | 2.675362 | 2.609393 | +0.065969 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | test | 44 | 2.672293 | 2.598666 | +0.073627 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | test | 45 | 2.685930 | 2.601693 | +0.084237 |
| variable_1h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_1h | test | 46 | 2.675494 | 2.599168 | +0.076326 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | validation | 42 | 2.506022 | 2.277860 | +0.228162 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | validation | 43 | 2.506907 | 2.270537 | +0.236370 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | validation | 44 | 2.499246 | 2.269694 | +0.229552 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | validation | 45 | 2.505538 | 2.289856 | +0.215682 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | validation | 46 | 2.518001 | 2.271893 | +0.246108 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | test | 42 | 2.628987 | 2.608617 | +0.020370 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | test | 43 | 2.651588 | 2.613834 | +0.037754 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | test | 44 | 2.663968 | 2.597776 | +0.066192 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | test | 45 | 2.652019 | 2.610836 | +0.041183 |
| variable_2h_p5_p15 | timeeh1_20261226T1616_55ff3d21a_2h | test | 46 | 2.651061 | 2.593909 | +0.057152 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | validation | 42 | 2.498799 | 2.241205 | +0.257594 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | validation | 43 | 2.483750 | 2.227516 | +0.256235 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | validation | 44 | 2.493043 | 2.231109 | +0.261934 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | validation | 45 | 2.484140 | 2.239213 | +0.244927 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | validation | 46 | 2.492529 | 2.243425 | +0.249104 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | test | 42 | 2.830379 | 2.552721 | +0.277657 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | test | 43 | 2.839028 | 2.560894 | +0.278134 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | test | 44 | 2.853294 | 2.556460 | +0.296834 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | test | 45 | 2.843560 | 2.559466 | +0.284095 |
| variable_day_p5_p15 | timeeh1_20261226T1616_55ff3d21a_day | test | 46 | 2.846092 | 2.564792 | +0.281300 |

- `timeeh1_20261226T1616_55ff3d21a_30min` 的审计清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/ec2049b3e92b085fc6e30586dbe5d79b420f444873dfb842d73823967a14ae1f/verified.json`
- `timeeh1_20261226T1616_55ff3d21a_1h` 的审计清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/f3566c7593d6e8d33c5a4bd479efd8de24dd7be715db3bf1b377b2d0db4f5046/verified.json`
- `timeeh1_20261226T1616_55ff3d21a_2h` 的审计清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/42b8f2ead95cf1203312151ae89fc1030a8f92ef37dc3d7278ae6d682893ec88/verified.json`
- `timeeh1_20261226T1616_55ff3d21a_day` 的审计清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/3342af48c19a1457fc54d0c5c1ba19a348f4d86155ce043e66e20d1f7c28a7e3/verified.json`

## 异常与追溯

本批无进程失败，未剔除采样。

路径相对于 CPU2 正式输出根。每项训练保留全部权重、首批、历史、日志与逐采样预测。独立审计的 review.json 按预测文件摘要引用原件，含每格核验误差。

### variable_30min_p5_p15

- 运行 `staeh1_20261227T0358_606982a69_30min_p5_p15`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `23576c2cc1341c9c266999b316ec6450f2e2e0cb624cb28328c15beeca00092c`，原生权重 SHA-256 `23576c2cc1341c9c266999b316ec6450f2e2e0cb624cb28328c15beeca00092c`
- 训练 `xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_30min_p5_p15`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/c682d52cfec2576dc23f149592c672b0962b8efcac736d62a57343985593be71/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/2aeac2f8031128e90c4e3fb22ffaaefb3ebc21960447f991760abfd212e95042/verified.json`

### variable_1h_p5_p15

- 运行 `staeh1_20261227T0358_606982a69_1h_p5_p15`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `0d44d8c062ad70b2341bdad3fafac9d3931f74ad784d1d002d30b2d2c812aeca`，原生权重 SHA-256 `289da435c4f54a6dfb48f8fa294043d7ae11cfa2ff76e4476870d1c4d498c03a`
- 训练 `xuancheng26/training_results_3s/datasets/variable_1h_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_1h_p5_p15`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/4f6d3a59b7e4b073f786c29baf9114a241205d6f0865b79e6359870ad1b5456e/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_1h_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/529f373aa9dce008e3369ffedaa007142329437d7935b009b2a62c39559e72a3/verified.json`

### variable_2h_p5_p15

- 运行 `staeh1_20261227T0358_606982a69_2h_p5_p15`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `ea0dce0765197b81f0eb0bee751d6d4c4200dd945fdc0f36886ec80535a33591`，原生权重 SHA-256 `ea0dce0765197b81f0eb0bee751d6d4c4200dd945fdc0f36886ec80535a33591`
- 训练 `xuancheng26/training_results_3s/datasets/variable_2h_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_2h_p5_p15`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/dbb757bb4defb58c9a78d5baf86fa4cf9a7947d9cc4768417d25d52e454f26b1/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_2h_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/a19cdaeffd5cd77a87cac1829524e31be9aef29605b6f599f46717fa4d56eab5/verified.json`

### variable_day_p5_p15

- 运行 `staeh1_20261227T0358_606982a69_day_p5_p15`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `163eb118805e1adf91f62deddd75aaf8d27c44a03763b09466455f18cdedce1c`，原生权重 SHA-256 `163eb118805e1adf91f62deddd75aaf8d27c44a03763b09466455f18cdedce1c`
- 训练 `xuancheng26/training_results_3s/datasets/variable_day_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_day_p5_p15`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/6a7b3f7e7bb92a076cd2bd65ee051c2366b762505a7b1d6dd67fa75b4fc96868/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_day_p5_p15/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p15/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/038db9b5ec95743e3746d9e3b26340e2d09e0e8728b6a8b1787dea941c6b9fac/verified.json`

### variable_30min_p5_p35

- 运行 `staeh1_20261227T0358_606982a69_30min_p5_p35`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `675d9b4538b19aad61fbbe0eac2ae8ff32da0a7a2af1383b0f138ca3c2f7b649`，原生权重 SHA-256 `187375ba67b6f39324bc626de25bd31e9a1ec604722519f33f852f2ab29e6b49`
- 训练 `xuancheng26/training_results_3s/datasets/variable_30min_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_30min_p5_p35`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/38458a963c424c7b3e9069c31725b72c96b5b5c173ce0c2d3da217342f285040/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_30min_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/7a659b86bdb15b4b71e2b41bb679ea56f3feb8cd95d749ebe2a37a2dc1ea8636/verified.json`

### variable_1h_p5_p35

- 运行 `staeh1_20261227T0358_606982a69_1h_p5_p35`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `fdcfdc0226c077e0e1bb0c4dc5071ffcc0974d91253d90ba112d07566d251fcd`，原生权重 SHA-256 `ffd9641162a2cf14aabce4fc6b6e7a968b083a798b347d10ddcc510b1ce17b60`
- 训练 `xuancheng26/training_results_3s/datasets/variable_1h_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_1h_p5_p35`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/7ee35866c9aac1a6288bff59316b29951adf33bf5a74ee54c5494acd0bceb86c/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_1h_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/2eef656e3ed70332a771effcdf067f9f89a6d29062acde4bd7ee79581361a504/verified.json`

### variable_2h_p5_p35

- 运行 `staeh1_20261227T0358_606982a69_2h_p5_p35`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `131bcd8a2f452e27940a5b45faf8c39f713e955f710473b8f7dc015ac8614df8`，原生权重 SHA-256 `131bcd8a2f452e27940a5b45faf8c39f713e955f710473b8f7dc015ac8614df8`
- 训练 `xuancheng26/training_results_3s/datasets/variable_2h_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_2h_p5_p35`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/09294bb6f7ae5dab650fca9fa9ba6488a38728fbef1eefed9bddef2b434ceb32/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_2h_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/29f33fcfecfba78cdead4301359f6e8d8247fba225c6505fe6412801525fc16b/verified.json`

### variable_day_p5_p35

- 运行 `staeh1_20261227T0358_606982a69_day_p5_p35`，终评代码 `829d38aea3fd0c3459253a5df04a1b8fb491d5b2`
- 主权重 SHA-256 `13b420811f88ad15ab259440eb620ad7de9ea36cb5fc5d9d2c64e6d94919bf67`，原生权重 SHA-256 `13b420811f88ad15ab259440eb620ad7de9ea36cb5fc5d9d2c64e6d94919bf67`
- 训练 `xuancheng26/training_results_3s/datasets/variable_day_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/training/seed_42/staeh1_20261227T0358_606982a69_day_p5_p35`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/012e4562ad56ae68f8429347154b96f1f007bb1d219ab19b2cbd43560003a299/verified.json`
- 审计 `xuancheng26/training_results_3s/datasets/variable_day_p5_p35/physical_independent_fcd_v1/staeformer/in_all_sp_c__out_all/p5_p35/staeformer_forecast_h1_direct/audit/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/v1`，清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/9b9c465e40e9f61bd8a531bec65122c4b6b381ab935e0e9cd41133a8078c1fd0/verified.json`


## 归档交接

批次 staeh1_20261227T0358_606982a69，代次 v1。来源 exp/mstt-baseline @ 829d38aea3fd0c3459253a5df04a1b8fb491d5b2。

v1_timeeh1_20261226T1616_55ff3d21a · 八组训练和审计通过，40 份验证和 40 份测试 · model/train/schedule/fit=42 · eval=42–46。CPU2 已逐文件验收 147 件。

- 原件 `xuancheng26/training_results_3s/audits/staeformer_forecast_h1/staeh1_20261227T0358_606982a69/products/report/all/v1`
- 清单 `xuancheng26/training_results_3s/registry/experiment_delivery/objects/73054df6f5d9312f8f8d705d126d7e639dbe108f23ce5d4edb777f0edef7c192/verified.json`
