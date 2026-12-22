# Stage 2 D80 四频配对结果

部分结果，缺项及失败见文末与 QC.json。

D80 同时移除独立 JointHour8、缩小 ST24 至 ST16、缩小主干 D96 至 D80。只能比较整体结构，不能将变化单独归因于任一因素。未冻结或继承参数，ST 保留官方日型与小时的 48 类。

模型及训练采样种子均为 42。验证按 42–46 平均物理流入 MAE 和原目标损失分别选优，测试只作最终评价。五次观测抽样共享一次训练，标准差用 ddof=1。下表为投影后五种子均值，差值为 D80 减同频同角色参照，负的 MAE 差表示改善。相对差除以参照绝对值，分母为零或缺失时留空。epoch 从 0 开始。

## 1h · variable_1h_p5_p15

固定分类包 1h/raw/k_4

|来源|experiment_id|run_id|流入 / 损失 epoch|总量 / 可训练|
|---|---|---|---|---|
|1h/d80_nojh_st16|state_aux_gate_nid16_tod8_st16_pe8_d80_no_jointhour_single_raw_k4|20261218T120105_6c417e6d_d80|58 / 84|130008 / 130008|
|1h/stage2_96|state_aux_gate_tod8_jointhour8_st24_pe8_single_raw_k4|20261212T092211_0a38136a|82 / 82|164264 / 164264|
|1h/e|state_aux_gate_tod8_jointhour8_projected_all|20261208T170949_cb11c8bc_e|87 / 87|699464 / 699464|
|1h/adaptive0|state_aux_gate_tod8_jointhour8_adaptive0_pretrain|20261211T225222_4e6e2c79|78 / 81|98984 / 98984|

|角色|切分|流入 MAE|对 D96|对 E|对 Adaptive0|流出 MAE|期初积存 MAE|期末积存 MAE|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|best_by_inflow|validation|2.20357|0.0342365|0.098812|-0.0292601|2.2309|0.751587|0.758352|
|best_by_inflow|test|2.54139|0.0727624|0.101437|-0.025006|2.56787|0.799196|0.804337|
|best_by_loss|validation|2.2128|0.043462|0.108037|-0.0226214|2.24038|0.739098|0.742124|
|best_by_loss|test|2.53608|0.0674528|0.0961276|-0.0287456|2.56215|0.783015|0.784775|

### 流入误差与低流量支持

- validation 最低训练流量分位合并样本 1407160，MAE 0.0320005，偏差 -0.0248497，相对 D96 的 MAE 差 0.0226794，偏差差值 -0.0158732。
- validation 训练均流最低的道路类别 3合并样本 2470840，MAE 0.0898977，偏差 -0.0573943，相对 D96 的 MAE 差 0.0226243，偏差差值 -0.00792962。
- validation 零目标合并样本 2945395，MAE 0.132601，偏差 0.0739293，相对 D96 的 MAE 差 0.00283469，偏差差值 -0.0403378。
- validation 最低正目标流量档合并样本 1375770，MAE 1.21474，偏差 -0.0156771，相对 D96 的 MAE 差 0.0295071，偏差差值 -0.204187。
- test 最低训练流量分位合并样本 1758950，MAE 0.0374836，偏差 -0.0341062，相对 D96 的 MAE 差 0.0278675，偏差差值 -0.0248282。
- test 训练均流最低的道路类别 3合并样本 3088550，MAE 0.0941305，偏差 -0.0682036，相对 D96 的 MAE 差 0.0273443，偏差差值 -0.0177021。
- test 零目标合并样本 3628425，MAE 0.126652，偏差 0.056705，相对 D96 的 MAE 差 0.0081725，偏差差值 -0.0457299。
- test 最低正目标流量档合并样本 1627220，MAE 1.23159，偏差 -0.165712，相对 D96 的 MAE 差 0.0401143，偏差差值 -0.227799。

### ST 时间主效应

- best_by_inflow uniform 的绝对能量 / 中心化能量占比为 D80 0.0662438 / 0.36083，D96 0.0722934 / 0.260038。
- best_by_inflow train_product 的绝对能量 / 中心化能量占比为 D80 0.067828 / 0.365234，D96 0.0809954 / 0.286765。
- best_by_loss uniform 的绝对能量 / 中心化能量占比为 D80 0.0709303 / 0.353743，D96 0.0722934 / 0.260038。
- best_by_loss train_product 的绝对能量 / 中心化能量占比为 D80 0.0719051 / 0.357388，D96 0.0809954 / 0.286765。

主角色验证 probe 流入 ΔMAE 为 zero_nid NA，zero_tod NA，zero_st NA，zero_pe NA，st_uniform_drop_time NA，mu_interaction_uniform NA，pure_interaction_uniform NA，st_svd_16 NA，st_svd_12 NA，st_svd_8 NA，st_svd_4 NA。

## 2h · variable_2h_p5_p15

固定分类包 2h/row_l2/k_4

|来源|experiment_id|run_id|流入 / 损失 epoch|总量 / 可训练|
|---|---|---|---|---|
|2h/d80_nojh_st16|state_aux_gate_nid16_tod8_st16_pe8_d80_no_jointhour_single_row_l2_k4|20261218T120105_4276f3f0_d80|82 / 82|130008 / 130008|
|2h/stage2_96|state_aux_gate_tod8_jointhour8_st24_pe8_single_row_l2_k4|20261212T092212_f8052d00|61 / 82|164264 / 164264|
|2h/e|state_aux_gate_tod8_jointhour8_projected_all|20261208T170949_925ad5a3_e|81 / 82|699464 / 699464|
|2h/adaptive0|state_aux_gate_tod8_jointhour8_adaptive0_pretrain|20261211T232456_9bf33036|51 / 73|98984 / 98984|

|角色|切分|流入 MAE|对 D96|对 E|对 Adaptive0|流出 MAE|期初积存 MAE|期末积存 MAE|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|best_by_inflow|validation|2.19626|0.0033163|0.0590742|-0.0741207|2.2268|0.740353|0.744627|
|best_by_inflow|test|2.47403|-0.00330046|0.0646164|-0.0147898|2.49939|0.767792|0.770766|
|best_by_loss|validation|2.19626|-0.0063931|0.0589978|-0.0781154|2.2268|0.740353|0.744627|
|best_by_loss|test|2.47403|0.0279759|0.0618332|-0.0555425|2.49939|0.767792|0.770766|

### 流入误差与低流量支持

- validation 最低训练流量分位合并样本 1407160，MAE 0.0391556，偏差 0.0367225，相对 D96 的 MAE 差 0.0320485，偏差差值 0.0410358。
- validation 训练均流最低的道路类别 3合并样本 2537320，MAE 0.111476，偏差 -0.0114999，相对 D96 的 MAE 差 0.0323962，偏差差值 0.0495295。
- validation 零目标合并样本 2945395，MAE 0.141449，偏差 0.127868，相对 D96 的 MAE 差 0.0399179，偏差差值 0.0380001。
- validation 最低正目标流量档合并样本 1375770，MAE 1.20685，偏差 0.0219998，相对 D96 的 MAE 差 0.0228817，偏差差值 0.0791809。
- test 最低训练流量分位合并样本 1758950，MAE 0.0329358，偏差 0.0277646，相对 D96 的 MAE 差 0.0257795，偏差差值 0.0317453。
- test 训练均流最低的道路类别 3合并样本 3171650，MAE 0.105938，偏差 -0.0213422，相对 D96 的 MAE 差 0.0272139，偏差差值 0.0387016。
- test 零目标合并样本 3628425，MAE 0.123819，偏差 0.108155，相对 D96 的 MAE 差 0.0326646，偏差差值 0.0284。
- test 最低正目标流量档合并样本 1627220，MAE 1.20104，偏差 -0.178271，相对 D96 的 MAE 差 0.00117509，偏差差值 0.0359628。

### ST 时间主效应

- best_by_inflow uniform 的绝对能量 / 中心化能量占比为 D80 0.0818118 / 0.432235，D96 0.0895598 / 0.341935。
- best_by_inflow train_product 的绝对能量 / 中心化能量占比为 D80 0.071335 / 0.385681，D96 0.0762635 / 0.2942。
- best_by_loss uniform 的绝对能量 / 中心化能量占比为 D80 0.0818118 / 0.432235，D96 0.0959804 / 0.340897。
- best_by_loss train_product 的绝对能量 / 中心化能量占比为 D80 0.071335 / 0.385681，D96 0.0816947 / 0.293688。

主角色验证 probe 流入 ΔMAE 为 zero_nid 1.54563，zero_tod 0.156899，zero_st 2.7429，zero_pe 0.143172，st_uniform_drop_time 1.01903，mu_interaction_uniform 2.6316，pure_interaction_uniform 1.27525，st_svd_16 0，st_svd_12 0.00580691，st_svd_8 0.0145824，st_svd_4 0.14728。

## 30min · variable_30min_p5_p15

固定分类包 30min/raw/k_5

|来源|experiment_id|run_id|流入 / 损失 epoch|总量 / 可训练|
|---|---|---|---|---|
|30min/d80_nojh_st16|state_aux_gate_nid16_tod8_st16_pe8_d80_no_jointhour_single_raw_k5|20261218T120105_1bc5a477_d80|54 / 91|130776 / 130776|
|30min/stage2_96|state_aux_gate_tod8_jointhour8_st24_pe8_single_raw_k5|20261212T092210_083e0eb4|95 / 87|165416 / 165416|
|30min/e|state_aux_gate_tod8_jointhour8_projected_all|20261208T170949_d053eed0_e|77 / 77|699464 / 699464|
|30min/adaptive0|state_aux_gate_tod8_jointhour8_adaptive0_pretrain|20261211T225222_42a57aa9|82 / 82|98984 / 98984|

|角色|切分|流入 MAE|对 D96|对 E|对 Adaptive0|流出 MAE|期初积存 MAE|期末积存 MAE|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|best_by_inflow|validation|2.20805|0.0150977|0.0915635|-0.00818482|2.23586|0.759522|0.765239|
|best_by_inflow|test|2.494|-0.0153951|0.0506201|-0.0262658|2.52183|0.802256|0.806601|
|best_by_loss|validation|2.21944|0.0262703|0.102949|0.00320042|2.24722|0.738317|0.741052|
|best_by_loss|test|2.49667|-0.020789|0.0532894|-0.0235965|2.52393|0.781681|0.783314|

### 流入误差与低流量支持

- validation 最低训练流量分位合并样本 1407160，MAE 0.0914195，偏差 0.0893793，相对 D96 的 MAE 差 0.024928，偏差差值 0.0228949。
- validation 训练均流最低的道路类别 4合并样本 2459760，MAE 0.147759，偏差 0.0567879，相对 D96 的 MAE 差 0.0284839，偏差差值 0.0255984。
- validation 零目标合并样本 2945395，MAE 0.213369，偏差 0.210013，相对 D96 的 MAE 差 0.0187378，偏差差值 0.0183034。
- validation 最低正目标流量档合并样本 1375770，MAE 1.14051，偏差 0.146752，相对 D96 的 MAE 差 -0.03208，偏差差值 -0.113499。
- test 最低训练流量分位合并样本 1758950，MAE 0.0875453，偏差 0.0840053，相对 D96 的 MAE 差 0.0194798，偏差差值 0.0160341。
- test 训练均流最低的道路类别 4合并样本 3074700，MAE 0.143135，偏差 0.0527495，相对 D96 的 MAE 差 0.0228503，偏差差值 0.0202786。
- test 零目标合并样本 3628425，MAE 0.199267，偏差 0.194902，相对 D96 的 MAE 差 0.0137487，偏差差值 0.0122885。
- test 最低正目标流量档合并样本 1627220，MAE 1.15972，偏差 0.0318937，相对 D96 的 MAE 差 -0.016654，偏差差值 -0.107499。

### ST 时间主效应

- best_by_inflow uniform 的绝对能量 / 中心化能量占比为 D80 0.063585 / 0.342938，D96 0.0914155 / 0.297806。
- best_by_inflow train_product 的绝对能量 / 中心化能量占比为 D80 0.0564824 / 0.33595，D96 0.0767383 / 0.278456。
- best_by_loss uniform 的绝对能量 / 中心化能量占比为 D80 0.0715233 / 0.339682，D96 0.091327 / 0.298023。
- best_by_loss train_product 的绝对能量 / 中心化能量占比为 D80 0.0633833 / 0.331402，D96 0.076633 / 0.278517。

主角色验证 probe 流入 ΔMAE 为 zero_nid 1.24188，zero_tod 0.163895，zero_st 2.27787，zero_pe 0.190741，st_uniform_drop_time 0.806896，mu_interaction_uniform 1.90129，pure_interaction_uniform 1.14794，st_svd_16 0，st_svd_12 0.00688539，st_svd_8 0.0393243，st_svd_4 0.134259。

## day · variable_day_p5_p15

固定分类包 day/row_l2/k_4

|来源|experiment_id|run_id|流入 / 损失 epoch|总量 / 可训练|
|---|---|---|---|---|
|day/d80_nojh_st16|state_aux_gate_nid16_tod8_st16_pe8_d80_no_jointhour_single_row_l2_k4|20261218T120105_1d912992_d80|81 / 96|130008 / 130008|
|day/stage2_96|state_aux_gate_tod8_jointhour8_st24_pe8_single_row_l2_k4|20261212T092212_88c14baa|84 / 84|164264 / 164264|
|day/e|state_aux_gate_tod8_jointhour8_projected_all|20261208T170949_c53c3cc0_e|87 / 87|699464 / 699464|
|day/adaptive0|state_aux_gate_tod8_jointhour8_adaptive0_pretrain|20261211T232456_aeea23ba|55 / 55|98984 / 98984|

|角色|切分|流入 MAE|对 D96|对 E|对 Adaptive0|流出 MAE|期初积存 MAE|期末积存 MAE|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|best_by_inflow|validation|2.21231|0.0437806|0.10604|-0.00565105|2.24365|0.741529|0.74788|
|best_by_inflow|test|2.44885|0.0584517|0.0940353|0.0153727|2.47792|0.76255|0.768191|
|best_by_loss|validation|2.21375|0.0452157|0.107475|-0.00421596|2.24393|0.737736|0.741915|
|best_by_loss|test|2.43974|0.0493453|0.0849289|0.00626637|2.46737|0.758691|0.762276|

### 流入误差与低流量支持

- validation 最低训练流量分位合并样本 1407160，MAE 0.0834555，偏差 0.0834021，相对 D96 的 MAE 差 0.067453，偏差差值 0.0681032。
- validation 训练均流最低的道路类别 3合并样本 2509620，MAE 0.147334，偏差 0.0414414，相对 D96 的 MAE 差 0.0677055，偏差差值 0.0773823。
- validation 零目标合并样本 2945395，MAE 0.203579，偏差 0.200505，相对 D96 的 MAE 差 0.0836532，偏差差值 0.0852504。
- validation 最低正目标流量档合并样本 1375770，MAE 1.16983，偏差 0.148225，相对 D96 的 MAE 差 -0.00952865，偏差差值 0.150843。
- test 最低训练流量分位合并样本 1758950，MAE 0.0807367，偏差 0.080554，相对 D96 的 MAE 差 0.0652254，偏差差值 0.0662819。
- test 训练均流最低的道路类别 3合并样本 3137025，MAE 0.145826，偏差 0.0401623，相对 D96 的 MAE 差 0.0659993，偏差差值 0.0770762。
- test 零目标合并样本 3628425，MAE 0.193465，偏差 0.19031，相对 D96 的 MAE 差 0.083323，偏差差值 0.0850841。
- test 最低正目标流量档合并样本 1627220，MAE 1.19638，偏差 0.101721，相对 D96 的 MAE 差 -0.0141101，偏差差值 0.168072。

### ST 时间主效应

- best_by_inflow uniform 的绝对能量 / 中心化能量占比为 D80 0.0714357 / 0.387598，D96 0.106658 / 0.361194。
- best_by_inflow train_product 的绝对能量 / 中心化能量占比为 D80 0.0631431 / 0.348018，D96 0.0939014 / 0.323622。
- best_by_loss uniform 的绝对能量 / 中心化能量占比为 D80 0.0717014 / 0.386411，D96 0.106658 / 0.361194。
- best_by_loss train_product 的绝对能量 / 中心化能量占比为 D80 0.0634081 / 0.347023，D96 0.0939014 / 0.323622。

主角色验证 probe 流入 ΔMAE 为 zero_nid NA，zero_tod NA，zero_st NA，zero_pe NA，st_uniform_drop_time NA，mu_interaction_uniform NA，pure_interaction_uniform NA，st_svd_16 NA，st_svd_12 NA，st_svd_8 NA，st_svd_4 NA。

## 统计口径与覆盖

完整四状态 MAE、RMSE、WAPE（%）、偏差及分母见 performance、raw_performance、groups、raw_groups。偏差为预测减真值，flow_bias 分开报告零目标、正目标分位、类别、训练流量和观测数，正偏差表示平均高估。守恒残差和负预测见 physical_diagnostics。

static_energy 的绝对能量为每表平均向量平方范数，等于宽度乘表 RMS 的平方。份额分母只含 D80 四表或 D96 五表，排除动态 Value32。分母变化、CKA 和谱不能直接证明功能迁移。uniform 为表项等权，train_product 为训练查表支持权重。ST 分解只作事后诊断，去均值占比见 st_decomposition，含均值占比见 component_energy。historical_st 复用已核验的 D96 结果。

两角色、两切分均先做完整 replay，再以 26/26/26/25/25 个全道路窗口逐项干预。mu_interaction 保留均值，pure_interaction 删除均值。SVD 保留全局均值并重建到 16 维。历史模型未做本批干预，不报告未经配对的历史差值。D80 的 JointHour 与 Adaptive 均不存在。

训练在线 MAE 包含参数更新和 dropout，不能与 eval MAE 直接相减解释泛化。cost 记录原训练与正式评价耗时，含数据读取和归档采集。replay_cost 另含回放核验，同轮只计一次。逐种子与功能明细见 tables/functional，表格索引、分片和重组见 tables/index.json 与 delivery.json。

## 失败和缺失

- 1h/d80_nojh_st16 gpu — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- 1h/d80_nojh_st16 gpu_condition — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- 1h/d80_nojh_st16 gpu_probes — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- 1h/d80_nojh_st16 gpu_replay — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- day/d80_nojh_st16 gpu — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- day/d80_nojh_st16 gpu_condition — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- day/d80_nojh_st16 gpu_probes — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv
- day/d80_nojh_st16 gpu_replay — ValueError: full validation mismatch; see gpu_baseline_reconciliation.csv

[查找本批原件和旧提交](../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
