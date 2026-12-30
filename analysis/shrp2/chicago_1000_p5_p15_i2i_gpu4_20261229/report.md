# SHRP2 Chicago 末片重建，TimeE 六通道与两条流入基线

## 测试集全网流入 MAE

用 12 个五分钟片的部分观测重建第 12 片的全量流入。MAE 的单位是每条有向路段每五分钟的进入次数，越低越好。表内为五次车辆采样的均值 ± 样本标准差。差值按基线减 TimeE，括号为差值除以该基线均值的百分比。各列用未舍入的原值计算。

| 频率 | TimeE-6 | STAEformer I2I | STID I2I | 对 STAEformer | 对 STID | 最低 MAE 与模型 |
|---|---:|---:|---:|---:|---:|---|
| 30min | 3.484621 ± 0.008981 | 3.869183 ± 0.024571 | 3.759456 ± 0.009509 | +0.384563（+9.94%） | +0.274835（+7.31%） | 3.484621 TimeE-6 |
| 1h | 3.639382 ± 0.014015 | 4.105278 ± 0.051052 | 4.113753 ± 0.008234 | +0.465896（+11.35%） | +0.474371（+11.53%） | 3.639382 TimeE-6 |
| 2h | 3.839574 ± 0.008323 | 4.336077 ± 0.011805 | 4.466269 ± 0.005909 | +0.496502（+11.45%） | +0.626694（+14.03%） | 3.839574 TimeE-6 |
| day | 3.696564 ± 0.024772 | 4.144776 ± 0.008362 | 4.158288 ± 0.006978 | +0.448212（+10.81%） | +0.461724（+11.10%） | 3.696564 TimeE-6 |
| 四频等权 | 3.665035 ± 0.008576 | 4.113829 ± 0.014215 | 4.124441 ± 0.005740 | +0.448793（+10.91%） | +0.459406（+11.14%） | 3.665035 TimeE-6 |
| 去 day 三频等权 | 3.654526 ± 0.007217 | 4.103513 ± 0.017739 | 4.113159 ± 0.006130 | +0.448987（+10.94%） | +0.458634（+11.15%） | 3.654526 TimeE-6 |

**30min 下，TimeE-6 最低，STID 第二，STAEformer 第三。** 另外三个频率的第二名均为 STAEformer。四频等权时，TimeE-6 相对 STAEformer 和 STID 分别降低 10.91% 和 11.14%。去掉 day 后仍分别降低 10.94% 和 11.15%，排序不变。

**优势大小随频率和场景变化。** 相对两条基线，TimeE 的绝对改善均在 30min 最小、2h 最大。四频等权后，day_05 上分别少错 0.493020 和 0.496709，day_10 上分别少错 0.404567 和 0.422103。两个测试场景都观察到改善。

## 两组配对与反例

下表为相同频率、相同抽样的基线 MAE 减 TimeE MAE。胜、平、负以 TimeE 为准，按未舍入值计。

| 频率 | 基线 | 42 | 43 | 44 | 45 | 46 | 胜/平/负 |
|---|---|---:|---:|---:|---:|---:|---:|
| 30min | STAEformer | +0.405797 | +0.392476 | +0.354792 | +0.384461 | +0.385287 | 5/0/0 |
| 1h | STAEformer | +0.506360 | +0.399252 | +0.487442 | +0.472850 | +0.463578 | 5/0/0 |
| 2h | STAEformer | +0.475779 | +0.507269 | +0.502820 | +0.503884 | +0.492760 | 5/0/0 |
| day | STAEformer | +0.415966 | +0.427738 | +0.471825 | +0.486559 | +0.438970 | 5/0/0 |
| 四频等权 | STAEformer | +0.450976 | +0.431684 | +0.454220 | +0.461939 | +0.445148 | 5/0/0 |
| 去 day 三频等权 | STAEformer | +0.462645 | +0.432999 | +0.448351 | +0.453732 | +0.447208 | 5/0/0 |
| 30min | STID | +0.269180 | +0.271742 | +0.291157 | +0.248948 | +0.293150 | 5/0/0 |
| 1h | STID | +0.462807 | +0.487691 | +0.480141 | +0.460238 | +0.480979 | 5/0/0 |
| 2h | STID | +0.629765 | +0.632459 | +0.623893 | +0.623534 | +0.623821 | 5/0/0 |
| day | STID | +0.426173 | +0.447414 | +0.496091 | +0.476610 | +0.462331 | 5/0/0 |
| 四频等权 | STID | +0.446981 | +0.459826 | +0.472820 | +0.452333 | +0.465070 | 5/0/0 |
| 去 day 三频等权 | STID | +0.453917 | +0.463964 | +0.465063 | +0.444240 | +0.465983 | 5/0/0 |

| TimeE 对照 | 四个频率均值胜/平/负 | 频率 × 采样胜/平/负 | 频率 × 场景 × 采样胜/平/负 | 最小场景采样差 |
|---|---:|---:|---:|---|
| STAEformer | 4/0/0 | 20/0/0 | 40/0/0 | 1h、day_10、43，+0.266246 |
| STID | 4/0/0 | 20/0/0 | 40/0/0 | 30min、day_10、45，+0.165128 |

合并测试场景后，TimeE 对 STAEformer 的最小差值出现在 30min 采样 44（+0.354792），对 STID 的最小差值出现在 30min 采样 45（+0.248948）。两组均无持平或落后的采样。上表的三种计数来自同一批预测，不能相加当作独立重复次数。

**两条基线的排序有反例。** 四频等权时 STAEformer 的 MAE 比 STID 低 0.010613，但采样 42、45 的顺序相反。1h 下 STAEformer 的均值仅低 0.008475，五次抽样中有三次由 STID 领先。day 下，STID 在 day_05 低 0.224742，在 day_10 高 0.251766。两场景方向相反，平均后只差 0.013512。

## 验证到测试及分场景表现

| 频率 | 模型 | 验证 MAE | 测试 MAE | 测试减验证 | 测试 RMSE | 测试 WAPE | 05 MAE | 10 MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 30min | TimeE-6 | 3.732886 | 3.484621 | -0.248265 | 6.986219 | 29.0165% | 3.463171 | 3.506070 |
| 30min | STAEformer | 4.146537 | 3.869183 | -0.277353 | 7.926863 | 32.2187% | 3.851964 | 3.886403 |
| 30min | STID | 4.127451 | 3.759456 | -0.367994 | 7.932524 | 31.3050% | 3.810782 | 3.708130 |
| 1h | TimeE-6 | 3.723372 | 3.639382 | -0.083989 | 7.619418 | 30.3052% | 3.738256 | 3.540509 |
| 1h | STAEformer | 4.026024 | 4.105278 | +0.079254 | 8.724369 | 34.1847% | 4.329086 | 3.881470 |
| 1h | STID | 3.934097 | 4.113753 | +0.179656 | 8.897033 | 34.2553% | 4.395204 | 3.832302 |
| 2h | TimeE-6 | 3.761275 | 3.839574 | +0.078299 | 8.271549 | 31.9722% | 3.958468 | 3.720681 |
| 2h | STAEformer | 4.109666 | 4.336077 | +0.226410 | 9.234733 | 36.1066% | 4.452926 | 4.219227 |
| 2h | STID | 4.133551 | 4.466269 | +0.332717 | 9.746243 | 37.1907% | 4.667490 | 4.265047 |
| day | TimeE-6 | 3.736468 | 3.696564 | -0.039904 | 7.730223 | 30.7813% | 3.656194 | 3.736934 |
| day | STAEformer | 4.198336 | 4.144776 | -0.053560 | 8.322865 | 34.5136% | 4.154191 | 4.135360 |
| day | STID | 4.603416 | 4.158288 | -0.445128 | 8.422909 | 34.6261% | 3.929450 | 4.387126 |
| 四频等权 | TimeE-6 | 3.738500 | 3.665035 | -0.073465 | 7.651852 | 30.5188% | 3.704022 | 3.626048 |
| 四频等权 | STAEformer | 4.120141 | 4.113829 | -0.006312 | 8.552208 | 34.2559% | 4.197042 | 4.030615 |
| 四频等权 | STID | 4.199629 | 4.124441 | -0.075187 | 8.749677 | 34.3443% | 4.200731 | 4.048151 |
| 去 day 三频等权 | TimeE-6 | 3.739178 | 3.654526 | -0.084652 | 7.625729 | 30.4313% | 3.719965 | 3.589086 |
| 去 day 三频等权 | STAEformer | 4.094076 | 4.103513 | +0.009437 | 8.628655 | 34.1700% | 4.211326 | 3.995700 |
| 去 day 三频等权 | STID | 4.065033 | 4.113159 | +0.048126 | 8.858600 | 34.2503% | 4.291159 | 3.935160 |

三个模型在 30min 和 day 的测试 MAE 均低于验证，在 2h 均高于验证。1h 下 TimeE 降低 0.083989，两条基线分别升高 0.079254 和 0.179656。验证 B 组与测试 E 组的需求不同，跨组差值不能单独说明泛化能力。

### 验证场景的流入 MAE

| 频率 | 02 TimeE-6 | 02 STAEformer | 02 STID | 07 TimeE-6 | 07 STAEformer | 07 STID |
|---|---:|---:|---:|---:|---:|---:|
| 30min | 3.620619 | 4.021362 | 3.978191 | 3.845153 | 4.271712 | 4.276711 |
| 1h | 3.652166 | 3.906575 | 3.847041 | 3.794577 | 4.145473 | 4.021153 |
| 2h | 3.653261 | 3.999575 | 3.950665 | 3.869290 | 4.219757 | 4.316437 |
| day | 3.708756 | 4.174312 | 4.143470 | 3.764181 | 4.222360 | 5.063362 |
| 四频等权 | 3.658700 | 4.025456 | 3.979842 | 3.818300 | 4.214826 | 4.419416 |
| 去 day 三频等权 | 3.642015 | 3.975837 | 3.925299 | 3.836340 | 4.212314 | 4.204767 |

### 测试场景的配对差

| 频率 | 场景 | 基线 | 差值及改善 | 胜/平/负 | 未改善采样 |
|---|---|---|---:|---:|---|
| 30min | day_05 | STAEformer | +0.388793（+10.09%） | 5/0/0 | 无 |
| 30min | day_05 | STID | +0.347611（+9.12%） | 5/0/0 | 无 |
| 30min | day_10 | STAEformer | +0.380333（+9.79%） | 5/0/0 | 无 |
| 30min | day_10 | STID | +0.202060（+5.45%） | 5/0/0 | 无 |
| 1h | day_05 | STAEformer | +0.590831（+13.65%） | 5/0/0 | 无 |
| 1h | day_05 | STID | +0.656948（+14.95%） | 5/0/0 | 无 |
| 1h | day_10 | STAEformer | +0.340962（+8.78%） | 5/0/0 | 无 |
| 1h | day_10 | STID | +0.291794（+7.61%） | 5/0/0 | 无 |
| 2h | day_05 | STAEformer | +0.494458（+11.10%） | 5/0/0 | 无 |
| 2h | day_05 | STID | +0.709022（+15.19%） | 5/0/0 | 无 |
| 2h | day_10 | STAEformer | +0.498546（+11.82%） | 5/0/0 | 无 |
| 2h | day_10 | STID | +0.544367（+12.76%） | 5/0/0 | 无 |
| day | day_05 | STAEformer | +0.497997（+11.99%） | 5/0/0 | 无 |
| day | day_05 | STID | +0.273256（+6.95%） | 5/0/0 | 无 |
| day | day_10 | STAEformer | +0.398426（+9.63%） | 5/0/0 | 无 |
| day | day_10 | STID | +0.650192（+14.82%） | 5/0/0 | 无 |
| 四频等权 | day_05 | STAEformer | +0.493020（+11.75%） | 5/0/0 | 无 |
| 四频等权 | day_05 | STID | +0.496709（+11.82%） | 5/0/0 | 无 |
| 四频等权 | day_10 | STAEformer | +0.404567（+10.04%） | 5/0/0 | 无 |
| 四频等权 | day_10 | STID | +0.422103（+10.43%） | 5/0/0 | 无 |
| 去 day 三频等权 | day_05 | STAEformer | +0.491360（+11.67%） | 5/0/0 | 无 |
| 去 day 三频等权 | day_05 | STID | +0.571194（+13.31%） | 5/0/0 | 无 |
| 去 day 三频等权 | day_10 | STAEformer | +0.406614（+10.18%） | 5/0/0 | 无 |
| 去 day 三频等权 | day_10 | STID | +0.346073（+8.79%） | 5/0/0 | 无 |

## TimeE 投影后四态测试 MAE

| 频率 | 流入 | 流出 | 期初存量 | 期末存量 | 四态均值 |
|---|---:|---:|---:|---:|---:|
| 30min | 3.484621 | 3.470084 | 1.138166 | 1.014904 | 2.276944 |
| 1h | 3.639382 | 3.565058 | 0.942779 | 0.942301 | 2.272380 |
| 2h | 3.839574 | 3.786305 | 0.928489 | 1.046259 | 2.400157 |
| day | 3.696564 | 3.628413 | 0.917193 | 0.982079 | 2.306062 |
| 四频等权 | 3.665035 | 3.612465 | 0.981656 | 0.996386 | 2.313886 |
| 去 day 三频等权 | 3.654526 | 3.607149 | 1.003144 | 1.001155 | 2.316494 |

## 实验口径与局限

原版 chicago_1000_v1/g01，shrp2_interval_v1、shrp2_completed_speed_v1、shrp2_chicago_variable_v1。保留 AMS 原序 4,805 条有向路段，渗透率 5%–15%。30min、1h、2h、day 每场景分别 34、17、9、1 段，末段分别 10、40、40、1000 分钟。各场景 200 片，每窗 12 片，重建末片 11–199。日历未知，day_index 保留 −1，day_type 取 0。TimeE 按历史片使用 TOD 与 JointHour，基线附逐片 TOD 和常量星期，STID 身份取末片。

模型、日程、拟合和训练采样种子均为 42。训练 A+C 的 01、03、06、08 共 756 窗，验证 B 的 02、07 与测试 E 的 05、10 各 378 窗。保留零值、尾批和负预测。验证与测试先按车辆抽样 42–46 各自评分。跨频在相同抽样内等权后计算均值和样本标准差（ddof=1）。相对改善用汇总后均值计算。WAPE 为绝对误差和除以真值绝对值和的百分比，分母为零单列。

TimeE-6 接收抽样四态及退出片有效经过的均速、计数，用投影后四态 MAE 加 0.5 倍投影前四态 MAE，批量 16，100 轮，保留按训练目标选出的副权重。三个残差分支按原整批重算激活，首批核对归一化、Dropout 输出与随机状态。两条基线只使用单通道观测流入并重建全量流入。STAEformer 用未掩码 Huber，微批 3 累积到 6，全局注意力只分查询，最多 300 轮，耐心 20。STID 用未掩码 MAE，批量 64，100 轮。主权重均为五采样验证流入 MAE 均值最小的最早轮，严格回载并复核后开放测试。

比较限于三种完整方案，输入信号、联合监督、架构和守恒投影同时有差异，无法从中识别单项贡献。每格只训练一次，五次抽样描述车辆抽样波动。测试仅有两个 E 组场景，与验证组需求不同，跨划分变化受流量水平影响。

## 权重与核验

轮次从 1 起计。峰值取训练记录中的 PyTorch 显存分配峰值。最后一列给出主轮与最终评分使用的版本，跨版本续训的分界见下文。

| 频率 | 模型 | 主轮/实际轮 | 峰值 MiB | 原生指标最大差 | 回载最大差 | 运行与训练版本 |
|---|---|---:|---:|---:|---:|---|
| 30min | TimeE-6 | 38/100 | 8975.9 | 3.55e-15 | 4.44e-16 | chicago_1000_p5_p15_i2i_gpu4_20261229_01 @ 495b1c1edb92ffe885172708b63c30155856db77 |
| 30min | STAEformer | 47/67 | 7582.5 | 3.55e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_02 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| 30min | STID | 77/100 | 2006.1 | 3.55e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_03 @ bdbe4629f08e1625bfa3b320933934487bddc768 |
| 1h | TimeE-6 | 51/100 | 8983.8 | 3.55e-15 | 4.44e-16 | chicago_1000_p5_p15_i2i_gpu4_20261229_04 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| 1h | STAEformer | 29/49 | 7585.2 | 3.55e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_05 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| 1h | STID | 79/100 | 2009.1 | 7.11e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_06 @ bdbe4629f08e1625bfa3b320933934487bddc768 |
| 2h | TimeE-6 | 49/100 | 8952.3 | 3.55e-15 | 4.44e-16 | chicago_1000_p5_p15_i2i_gpu4_20261229_07 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| 2h | STAEformer | 27/47 | 7585.2 | 7.11e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_08 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| 2h | STID | 100/100 | 2006.1 | 7.11e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_09 @ 495b1c1edb92ffe885172708b63c30155856db77 |
| day | TimeE-6 | 47/100 | 8999.5 | 3.55e-15 | 4.44e-16 | chicago_1000_p5_p15_i2i_gpu4_20261229_10 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| day | STAEformer | 10/30 | 7582.5 | 7.11e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_11 @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9 |
| day | STID | 59/100 | 2006.1 | 7.11e-15 | 0 | chicago_1000_p5_p15_i2i_gpu4_20261229_12 @ 495b1c1edb92ffe885172708b63c30155856db77 |

12 项均从头训练，未使用 GPU2 旧批结果。12 次主权重回载，最终验证、测试各 60 组。每组 378 窗、1,816,290 个流入点，每个划分共 108,977,400 个模型流入点，含多个模型对同一目标的评分。验证与测试分别保留 23,584,560 和 26,183,820 个零真值，5,276,557 和 5,516,741 个负预测。各组 WAPE 分母均大于零。

按来源、数据集、划分、采样、场景、目标片号和字符串路段 ID 配对。核对 96 组场景及采样的车辆名单摘要、日程和分段边界，首、中、末窗分别对应 11、105、199 片。同频输入流入与目标在标准化前后均逐块一致，最大差 0。非有限、错位、重复和缺失均为 0，真实四态守恒残差为 0。指标以 float64 分块独立复算。

真实首批中，TimeE 的交通输入和预测末维为 6 和 4，两条 I2I 均为 1 和 1。STAEformer 的输入投影为 3 列，STID 的展平投影为 36 列，附加的时间列逐点核对差为 0。按 TimeE、STAEformer、STID 的顺序，每轮分别更新 48、126、12 次，训练最后一批分别有 4、6、52 窗。

- 原生指标差最大值 7.1054274e-15，位置 chicago_1000_p5_p15_i2i_gpu4_20261229_06 / test / 42 / inflow_wape
- 回载差最大值 4.4408921e-16，位置 chicago_1000_p5_p15_i2i_gpu4_20261229_01 / validation / 44 / mae
- 预测反标准化差最大值 0，位置 chicago_1000_p5_p15_i2i_gpu4_20261229_01 / validation / 42 / 0 / 0 / 0 / 0
- 投影守恒绝对残差最大值 9.9182129e-05，位置 chicago_1000_p5_p15_i2i_gpu4_20261229_07 / validation / 46 / day_07 / 192 / 2371

## GPU4 调度与恢复

批次 `chicago_1000_p5_p15_i2i_gpu4_20261229` 全程按物理 UUID 统计，从预留到确认退出的并发峰值为 4 张卡。16 次派发中，9 次用空卡，7 次共卡。共卡的尝试后缀为 `04_001`、`05_002`、`06_001`、`08_001`、`08_002`、`09_001`、`12_001`。首次任务退出后仍执行四卡上限。日志中有 4 条等待记录，未观察到锁争用，无法据此验证不同队列同时抢锁时的行为。

### 控制器交接

下表时间均为 UTC。启动环境见 [GPU4 入口说明](../../../MSTT/README.md)。首启使用 `python -B -u -m MSTT.shrp2.i2i run`，两次接回均使用 `python -B -u -m MSTT.shrp2.i2i resume`。三个控制器共用同一份计划、进程身份和物理锁记录。

| 启动时间 | 控制器 PID | tmux 窗格 | 执行版本 | 结局 |
|---|---:|---|---|---|
| 12-29 15:55:35 | 4014743 | `%0` | `bdbe4629f08e1625bfa3b320933934487bddc768` | 16:11:41 中断，调整 TimeE 显存使用 |
| 12-29 16:12:24 | 4026508 | `%1` | `495b1c1edb92ffe885172708b63c30155856db77` | 16:23:03 中断，补充 STAEformer 的同形状空卡峰值证据 |
| 12-29 16:24:02 | 4039263 | `%0` | `f794d38856e667b23eeabeedf2cc2c241c6e4ea9` | 12-30 03:40:03 整批验收通过 |

两次 `KeyboardInterrupt` 均保留在索引和 `execution/failure_*.json`。按 PID、启动时钟和锁接回存活任务。STAEformer 的共卡预算使用同型号空卡上至少两个完整训练轮、五采样验证和保存的峰值。主权重在 CPU 读取，最终验证和测试沿用每轮验证的无梯度前向。TimeE 的峰值证据覆盖完整监控和测试。

### 四次保护性退让

| 任务 | 首次 PID → 重派 PID | 物理卡号 | 退让原因 | 有效训练轮次与执行版本 |
|---|---|---|---|---|
| 01 · 30min TimeE-6 | 4023111 → 4027289 | 3 → 3 | 首轮显存余量不足，无已完成轮 | 第 1–100 轮用 `495b1c1e` |
| 02 · 30min STAEformer | 4015982 → 4084558 | 1 → 1 | 第 20 轮遥测超时 | 第 1–19 轮用 `bdbe4629`，第 20–67 轮用 `f794d388` |
| 05 · 1h STAEformer | 4023821 → 4094435 | 2 → 7 | 第 18 轮遥测超时 | 第 1–17 轮用 `bdbe4629`，第 18–49 轮用 `f794d388` |
| 08 · 2h STAEformer | 4041494 → 4094522 | 7 → 5 | 第 14 轮遥测超时 | 第 1–13 轮及续训的第 14–47 轮均用 `f794d388` |

01 在空卡上触发保护后，启用可扩展显存段和三个残差分支重算，保留整批 16 窗、随机流和显存保护阈值。02、05、08 在 12 月 29 日 17:40 前后连续探测超时，均从本批同一运行的 `last_checkpoint.pt` 恢复。逐轮比对样本顺序摘要，同模型各频在重叠轮次完全一致。四次退让的退出码均为 75，12 个最终工作进程均以 0 退出。无待派、活跃或未修复任务，本批 GPU 锁与预留均已释放。

## CPU2 原件与检索

[数据验收报告](../chicago_1000_v1/report.md)对应的根清单 SHA-256 为 `4f0bfff56bfa30761e6a861d681f45687b15d5c0c9fb2b3a3800d2d15cbbdcb7`。正式结果位于 CPU2 挂载，原位逐文件核对相对路径、字节数、SHA-256、清单覆盖和回执。下列数量均含各目录自身的 `manifest.json`，外置回执另计。

| 原件 | 回执数 | 文件数 | 字节数 |
|---|---:|---:|---:|
| 正式训练 | 12 | 806 | 10,936,653,343 |
| 逐项审计 | 12 | 60 | 311,194 |
| 联合审计 | 1 | 199 | 5,460,100 |
| 合计 | 25 | 1,065 | 10,942,424,637 |

联合审计目录为 `shrp2/audits/last_slot_reconstruction/chicago_1000_p5_p15_i2i_gpu4_20261229/products/report/all/g01/`。下列相对路径和回执可在[实验索引](../../EXPERIMENT_INDEX.md)交叉查询。

- `draws.csv`、`paired.csv`、`summary.json` 分别给出逐场景及逐采样分数、配对差和汇总指标。`pairs.json` 记录车辆、日程与对齐证据。
- `runs.csv`、`timeline.csv` 与 `execution/` 保留实际版本、派发、进程、退让、恢复和退出证据。`execution/plan.json` 冻结 12 项配置。`execution/<尝试号>/` 下的 `worker.log`、`heartbeat.json` 和 `phases.jsonl` 可按 PID 和时间追查进度。
- 在 `task_runtime.tasks_root()/<批次>/` 下，`controller-*.log` 和 `execution/accepted.json` 记录最后的交付状态。该验收记录在联合审计封存之后写入。
- `sources.json`、`individual.json` 关联各项正式训练与逐项审计。每个训练目录均有 `training_history.json`、`last_checkpoint.pt`、`best_checkpoint.pt`、`validation_reload.json` 和 `predictions/seed_*/`。TimeE 另存 `best_by_loss_checkpoint.pt`。

### 逐项路径与回执

- shrp2/training_results/datasets/variable_30min_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_30min_mstt_allspc2all_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_01，回执 shrp2/training_results/registry/experiment_delivery/objects/2c729317ee7973f0de2f13ac8467d4909c69744bcb5be040b353ac021343b9a7/verified.json
  - shrp2/training_results/datasets/variable_30min_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_30min_mstt_allspc2all_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/e191cbd5cb1794c583f965750b93c7377eb89f9271555e5a6ed9cedbe2747cb6/verified.json
- shrp2/training_results/datasets/variable_30min_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_30min_staeformer_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_02，回执 shrp2/training_results/registry/experiment_delivery/objects/896a2ab881bed770eb14e4125e8a3722e5140950270759815bec1bca3d1859dd/verified.json
  - shrp2/training_results/datasets/variable_30min_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_30min_staeformer_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/8f76a36bc891a9b9d7c0ced237c3310719346b9f2643a7f1fdb2dac09daf3445/verified.json
- shrp2/training_results/datasets/variable_30min_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_30min_stid_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_03，回执 shrp2/training_results/registry/experiment_delivery/objects/bd060ed174da5b6b9908368b201ef94edd6b1cb19f68cb4be156db6ee82717f9/verified.json
  - shrp2/training_results/datasets/variable_30min_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_30min_stid_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/798fd89564c26a25e1ba2a1b4d55064068e1cd9900fa0e1a7bc9b52080801d5e/verified.json
- shrp2/training_results/datasets/variable_1h_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_1h_mstt_allspc2all_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_04，回执 shrp2/training_results/registry/experiment_delivery/objects/137b6a5034503199df204af72685c9e7b04b40af81e1e81fd226905df9a68b07/verified.json
  - shrp2/training_results/datasets/variable_1h_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_1h_mstt_allspc2all_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/88c43ad7129a1f9d9a225d2dc9eca76685dc2edf60ac5dc76bed684c56783eb5/verified.json
- shrp2/training_results/datasets/variable_1h_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_1h_staeformer_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_05，回执 shrp2/training_results/registry/experiment_delivery/objects/5fe9a175496d192b047831e85b7b617d70e21d58208c79ec9275b7299d9cb166/verified.json
  - shrp2/training_results/datasets/variable_1h_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_1h_staeformer_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/719a1d98c2090b4854dbb5670406dc423911cefa5b343cd0c7bbfa465b8b757e/verified.json
- shrp2/training_results/datasets/variable_1h_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_1h_stid_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_06，回执 shrp2/training_results/registry/experiment_delivery/objects/c2c278caaab6def851c0b46515fd43ff37fcdc060636bea02cec7a79b0fc8eb3/verified.json
  - shrp2/training_results/datasets/variable_1h_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_1h_stid_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/102d2b43efdde3fd09c30e05b247537ea5f374ebefb6f375f043440591bfbb44/verified.json
- shrp2/training_results/datasets/variable_2h_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_2h_mstt_allspc2all_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_07，回执 shrp2/training_results/registry/experiment_delivery/objects/616994cdca1d60d1d046364bfc9ede4c9f3a2306f98cd8c12ec08a597ab04981/verified.json
  - shrp2/training_results/datasets/variable_2h_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_2h_mstt_allspc2all_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/5cfa4541c1f12f7f9b55e7145d6df78736208d268f21f0329c411f097def3d57/verified.json
- shrp2/training_results/datasets/variable_2h_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_2h_staeformer_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_08，回执 shrp2/training_results/registry/experiment_delivery/objects/47b88b24083e581f4706f060cb3131794d14e57496f4b145207d692c371e0b06/verified.json
  - shrp2/training_results/datasets/variable_2h_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_2h_staeformer_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/388da79363c43389416c45dcd45f17184a0d83ddaeb86be130dc555fd3cb95ac/verified.json
- shrp2/training_results/datasets/variable_2h_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_2h_stid_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_09，回执 shrp2/training_results/registry/experiment_delivery/objects/7ad0a6f6a24e09c7aec0dec30ea9b26e58935e23d829925b6a992fe68c1f5260/verified.json
  - shrp2/training_results/datasets/variable_2h_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_2h_stid_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/66212a380175e314b519a8f7bbd655b3170d126e2ad06ae039f8a4f970ab648a/verified.json
- shrp2/training_results/datasets/variable_day_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_day_mstt_allspc2all_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_10，回执 shrp2/training_results/registry/experiment_delivery/objects/868f47d2504ecefd5105388a697bd3aaf12bf2325d3ca3141d4d8db87a1613aa/verified.json
  - shrp2/training_results/datasets/variable_day_p5_p15/physical_shrp2_interval_v1/MSTT/in_all_sp_c__out_all/p5_p15/chicago_last_day_mstt_allspc2all_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/5ab67b866c88de3950a1772028d2054388f5d3e6fb7952e90c1b05eb2645ba80/verified.json
- shrp2/training_results/datasets/variable_day_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_day_staeformer_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_11，回执 shrp2/training_results/registry/experiment_delivery/objects/c2ebb3cc6f13994cc3c1fc0982d5c498e6a9c14063c29642f7ae08b75fe9858b/verified.json
  - shrp2/training_results/datasets/variable_day_p5_p15/physical_shrp2_interval_v1/staeformer/in_inflow__out_inflow/p5_p15/chicago_last_day_staeformer_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/4afe7384598bf9c83fd3b67d23fe6b7a211d09aa82b95e5c29a4e00e3722c165/verified.json
- shrp2/training_results/datasets/variable_day_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_day_stid_i2i_gpu4_v2/training/seed_42/chicago_1000_p5_p15_i2i_gpu4_20261229_12，回执 shrp2/training_results/registry/experiment_delivery/objects/cc1cb490a6809036c9b79b77235f5c147cdd91675cf27e8a3c3aefce6719cb60/verified.json
  - shrp2/training_results/datasets/variable_day_p5_p15/physical_shrp2_interval_v1/stid/in_inflow__out_inflow/p5_p15/chicago_last_day_stid_i2i_gpu4_v2/audit/last_slot_validation/chicago_1000_p5_p15_i2i_gpu4_20261229/g01，回执 shrp2/training_results/registry/experiment_delivery/objects/ead6ae4e5817c92497b96f837da5713f2f7e54f5cefc4bfe174dc0a465ca37ea/verified.json


## 归档交接

批次 chicago_1000_p5_p15_i2i_gpu4_20261229，代次 g01。来源 exp/mstt-functional-routing @ f794d38856e667b23eeabeedf2cc2c241c6e4ea9。

60 组验证、60 组测试 · manifest.json · 5460100 B · 回执 SHA-256 1bd4e2ed03e917158ea740cc6be3274805e7f9b4b48ed6d4ed15bfcd44e545d3。CPU2 已逐文件验收 199 件。

- 原件 `shrp2/audits/last_slot_reconstruction/chicago_1000_p5_p15_i2i_gpu4_20261229/products/report/all/g01`
- 外置回执 `shrp2/training_results/registry/experiment_delivery/objects/fa43b596fc2254c0afec1439c39838539e863251db0fc3dae7f04b5863af4f46/verified.json`
