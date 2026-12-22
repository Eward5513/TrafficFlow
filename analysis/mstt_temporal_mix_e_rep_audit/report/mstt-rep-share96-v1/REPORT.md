# mstt-rep-share96-v1

状态 partial。32 个逻辑槽，实际启动 28，完成训练 28，已验收等价训练 4。物理 GPU 并发峰值 6。
训练 {'ok': 28, 'reused': 4}。评价 {'ok': 28, 'reused': 4}。发布 {'ok': 28, 'reused': 4}。归档 {'ok': 28, 'reused': 4}。审计 {'ok': 2183, 'reused': 244, 'failed': 1}。

## 投影后流入 MAE

每个频率先对五次采样等权，再对四频等权。仅展示四频齐全的结果。单次初始化的采样差异不能推断训练显著性。

|变体|角色|切分|MAE|最差频率|最大 MAE|平均预测绝对偏差|两两差|
|---|---|---|---:|---|---:|---:|---:|
|C0|best_by_inflow|validation|2.159464|30min|2.197510|2.032386|1.099364|
|C1|best_by_inflow|validation|2.158037|30min|2.206162|2.027770|1.111028|
|C2|best_by_inflow|validation|2.158037|30min|2.206162|2.027770|1.111028|
|C3|best_by_inflow|validation|2.152724|2h|2.172753|2.027987|1.086513|
|A48|best_by_inflow|validation|2.119130|30min|2.128100|2.002374|1.049695|
|A56|best_by_inflow|validation|2.291726|1h|2.317617|2.152681|1.183880|
|ST|best_by_inflow|validation|2.180436|1h|2.196585|2.054165|1.097455|
|Full|best_by_inflow|validation|2.173095|2h|2.192110|2.048480|1.090362|
|e|best_by_inflow|validation|2.116175|2h|2.137181|1.997200|1.057647|
|stage2_96|best_by_inflow|validation|2.180940|30min|2.192956|2.057780|1.083107|
|C0|best_by_loss|validation|2.161425|30min|2.197510|2.034393|1.099571|
|C1|best_by_loss|validation|2.161595|30min|2.219947|2.035205|1.095888|
|C2|best_by_loss|validation|2.161595|30min|2.219947|2.035205|1.095888|
|C3|best_by_loss|validation|2.152724|2h|2.172753|2.027987|1.086513|
|A48|best_by_loss|validation|2.119738|30min|2.129915|2.001570|1.054654|
|A56|best_by_loss|validation|2.350756|2h|2.401979|2.154546|1.423588|
|ST|best_by_loss|validation|2.180951|1h|2.196585|2.055153|1.095288|
|Full|best_by_loss|validation|2.173898|2h|2.192110|2.048597|1.093037|
|e|best_by_loss|validation|2.116195|2h|2.137257|1.997216|1.057267|
|stage2_96|best_by_loss|validation|2.183421|2h|2.202648|2.059597|1.085365|
|C0|best_by_inflow|test|2.420671|1h|2.465450|2.297503|1.144465|
|C1|best_by_inflow|test|2.438007|30min|2.499752|2.314496|1.148836|
|C2|best_by_inflow|test|2.438007|30min|2.499752|2.314496|1.148836|
|C3|best_by_inflow|test|2.431739|30min|2.482638|2.312573|1.127788|
|A48|best_by_inflow|test|2.434149|30min|2.455991|2.324639|1.085806|
|A56|best_by_inflow|test|2.617799|1h|2.711057|2.481875|1.240841|
|ST|best_by_inflow|test|2.464047|30min|2.531266|2.345099|1.134290|
|Full|best_by_inflow|test|2.460709|30min|2.526370|2.342528|1.132730|
|e|best_by_inflow|test|2.411892|30min|2.443383|2.298576|1.098675|
|stage2_96|best_by_inflow|test|2.461439|30min|2.509398|2.344494|1.124316|
|C0|best_by_loss|test|2.420662|1h|2.465413|2.297535|1.144584|
|C1|best_by_loss|test|2.436940|1h|2.483598|2.316240|1.135632|
|C2|best_by_loss|test|2.436940|1h|2.483598|2.316240|1.135632|
|C3|best_by_loss|test|2.431739|30min|2.482638|2.312573|1.127788|
|A48|best_by_loss|test|2.428559|30min|2.464419|2.317554|1.090791|
|A56|best_by_loss|test|2.683761|1h|2.815930|2.492673|1.481901|
|ST|best_by_loss|test|2.459290|30min|2.531266|2.340487|1.132599|
|Full|best_by_loss|test|2.455439|30min|2.526370|2.336312|1.135521|
|e|best_by_loss|test|2.412588|30min|2.443383|2.299325|1.098290|
|stage2_96|best_by_loss|test|2.455636|30min|2.517462|2.338306|1.124571|

## 同窗口差值

负 MAE 差表示改善。G 为逐频缩小 D96 与 E 差距的比例后取均值，分母绝对值不大于 1e-8 记 NA。复核标志仅用于工程筛查。偏差和两两差分别汇总，避免掩盖敏感性下降伴随的偏差上升。

|变体|对照|切分|角色|MAE 差|最差频率差|偏差变化|两两差变化|G|复核|
|---|---|---|---|---:|---:|---:|---:|---:|---|
|C0|e|validation|best_by_inflow|0.043289|0.081020|0.035186|0.041717|NA|False|
|C1|C0|validation|best_by_inflow|-0.001427|0.008652|-0.004617|0.011664|NA|NA|
|C1|e|validation|best_by_inflow|0.041862|0.089672|0.030570|0.053381|NA|False|
|C2|C1|validation|best_by_inflow|0.000000|0.000000|0.000000|0.000000|NA|NA|
|C2|C0|validation|best_by_inflow|-0.001427|0.008652|-0.004617|0.011664|NA|NA|
|C2|e|validation|best_by_inflow|0.041862|0.089672|0.030570|0.053381|NA|False|
|C3|C2|validation|best_by_inflow|-0.005313|0.014100|0.000217|-0.024515|NA|NA|
|C3|e|validation|best_by_inflow|0.036549|0.053244|0.030787|0.028866|NA|False|
|A48|e|validation|best_by_inflow|0.002954|0.011610|0.005174|-0.007952|NA|NA|
|A56|A48|validation|best_by_inflow|0.172596|0.204618|0.150307|0.134184|NA|NA|
|A56|e|validation|best_by_inflow|0.175550|0.212858|0.155481|0.126232|NA|NA|
|ST|stage2_96|validation|best_by_inflow|-0.000504|0.027252|-0.003615|0.014348|0.0163|NA|
|ST|e|validation|best_by_inflow|0.064261|0.091827|0.056965|0.039808|0.0163|NA|
|Full|stage2_96|validation|best_by_inflow|-0.007845|0.009835|-0.009300|0.007255|0.0998|NA|
|Full|ST|validation|best_by_inflow|-0.007341|0.019752|-0.005685|-0.007094|0.0998|NA|
|Full|e|validation|best_by_inflow|0.056920|0.074410|0.051280|0.032715|0.0998|NA|
|stage2_96|e|validation|best_by_inflow|0.064765|0.076466|0.060579|0.025460|NA|NA|
|C0|e|validation|best_by_loss|0.045231|0.081020|0.037177|0.042304|NA|NA|
|C1|C0|validation|best_by_loss|0.000170|0.022437|0.000812|-0.003684|NA|NA|
|C1|e|validation|best_by_loss|0.045400|0.103457|0.037990|0.038620|NA|NA|
|C2|C1|validation|best_by_loss|0.000000|0.000000|0.000000|0.000000|NA|NA|
|C2|C0|validation|best_by_loss|0.000170|0.022437|0.000812|-0.003684|NA|NA|
|C2|e|validation|best_by_loss|0.045400|0.103457|0.037990|0.038620|NA|NA|
|C3|C2|validation|best_by_loss|-0.008871|0.014100|-0.007219|-0.009374|NA|NA|
|C3|e|validation|best_by_loss|0.036530|0.053244|0.030771|0.029246|NA|NA|
|A48|e|validation|best_by_loss|0.003543|0.013425|0.004354|-0.002613|NA|NA|
|A56|A48|validation|best_by_loss|0.231018|0.274695|0.152976|0.368934|NA|NA|
|A56|e|validation|best_by_loss|0.234562|0.279633|0.157330|0.366321|NA|NA|
|ST|stage2_96|validation|best_by_loss|-0.002470|0.027252|-0.004445|0.009923|0.0326|NA|
|ST|e|validation|best_by_loss|0.064756|0.091827|0.057937|0.038021|0.0326|NA|
|Full|stage2_96|validation|best_by_loss|-0.009523|0.012342|-0.011000|0.007673|0.1242|NA|
|Full|ST|validation|best_by_loss|-0.007053|0.017693|-0.006555|-0.002251|0.1242|NA|
|Full|e|validation|best_by_loss|0.057703|0.076918|0.051382|0.035770|0.1242|NA|
|stage2_96|e|validation|best_by_loss|0.067226|0.076678|0.062382|0.028098|NA|NA|
|C0|e|test|best_by_inflow|0.008779|0.025494|-0.001073|0.045791|NA|NA|
|C1|C0|test|best_by_inflow|0.017336|0.066848|0.016993|0.004370|NA|NA|
|C1|e|test|best_by_inflow|0.026115|0.056369|0.015920|0.050161|NA|NA|
|C2|C1|test|best_by_inflow|0.000000|0.000000|0.000000|0.000000|NA|NA|
|C2|C0|test|best_by_inflow|0.017336|0.066848|0.016993|0.004370|NA|NA|
|C2|e|test|best_by_inflow|0.026115|0.056369|0.015920|0.050161|NA|NA|
|C3|C2|test|best_by_inflow|-0.006268|0.009105|-0.001923|-0.021048|NA|NA|
|C3|e|test|best_by_inflow|0.019847|0.039255|0.013997|0.029113|NA|NA|
|A48|e|test|best_by_inflow|0.022257|0.041842|0.026063|-0.012869|NA|NA|
|A56|A48|test|best_by_inflow|0.183650|0.274351|0.157236|0.155035|NA|NA|
|A56|e|test|best_by_inflow|0.205907|0.271102|0.183299|0.142167|NA|NA|
|ST|stage2_96|test|best_by_inflow|0.002608|0.021868|0.000605|0.009974|0.0581|NA|
|ST|e|test|best_by_inflow|0.052156|0.087883|0.046523|0.035616|0.0581|NA|
|Full|stage2_96|test|best_by_inflow|-0.000730|0.016972|-0.001966|0.008414|0.0118|NA|
|Full|ST|test|best_by_inflow|-0.003338|0.018792|-0.002572|-0.001561|0.0118|NA|
|Full|e|test|best_by_inflow|0.048817|0.082987|0.043952|0.034055|0.0118|NA|
|stage2_96|e|test|best_by_inflow|0.049548|0.067917|0.045918|0.025641|NA|NA|
|C0|e|test|best_by_loss|0.008074|0.025458|-0.001790|0.046294|NA|NA|
|C1|C0|test|best_by_loss|0.016278|0.037650|0.018704|-0.008952|NA|NA|
|C1|e|test|best_by_loss|0.024352|0.043642|0.016914|0.037341|NA|NA|
|C2|C1|test|best_by_loss|0.000000|0.000000|0.000000|0.000000|NA|NA|
|C2|C0|test|best_by_loss|0.016278|0.037650|0.018704|-0.008952|NA|NA|
|C2|e|test|best_by_loss|0.024352|0.043642|0.016914|0.037341|NA|NA|
|C3|C2|test|best_by_loss|-0.005201|0.012084|-0.003666|-0.007844|NA|NA|
|C3|e|test|best_by_loss|0.019151|0.039255|0.013248|0.029498|NA|NA|
|A48|e|test|best_by_loss|0.015972|0.037829|0.018228|-0.007500|NA|NA|
|A56|A48|test|best_by_loss|0.255202|0.379224|0.175120|0.391110|NA|NA|
|A56|e|test|best_by_loss|0.271173|0.375975|0.193348|0.383610|NA|NA|
|ST|stage2_96|test|best_by_loss|0.003654|0.021160|0.002181|0.008027|-0.0291|NA|
|ST|e|test|best_by_loss|0.046702|0.087883|0.041162|0.034308|-0.0291|NA|
|Full|stage2_96|test|best_by_loss|-0.000197|0.012545|-0.001994|0.010950|0.0541|NA|
|Full|ST|test|best_by_loss|-0.003851|0.006059|-0.004175|0.002923|0.0541|NA|
|Full|e|test|best_by_loss|0.042852|0.082987|0.036987|0.037231|0.0541|NA|
|stage2_96|e|test|best_by_loss|0.043049|0.074078|0.038981|0.026281|NA|NA|

## C1 到 C2 的换组关联

只用 C1 训练 A 的主目标负余弦比例锁定分层。表内三项差值均以正值为改善。B 为同一 C1 模型和共同模板的边统计，验证收益为主角色投影后流入 MAE 的 C1 减 C2。相对收益为配对内高冲突减低冲突。每频至少两对，五次采样共享一份模型权重。

|频率|迁移|对数|未配对|平均均流差|B 支持对数|全组 B 负率下降|验证收益|相对收益|证据充足|
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
|30min|moved|0|0|NA|0|0|0|NA|False|
|30min|kept|246|0|10.3709|246|0|0|0|False|
|1h|moved|0|0|NA|0|0|0|NA|False|
|1h|kept|246|0|8.78898|246|0|0|0|False|
|2h|moved|0|0|NA|0|0|0|NA|False|
|2h|kept|246|0|8.23217|246|0|0|0|False|
|day|moved|0|0|NA|0|0|0|NA|False|
|day|kept|246|0|9.5072|246|0|0|0|False|

moved 的有效频率为 0/4，联合方向为 insufficient。相对收益为正的频率数 NA，最差频率 NA，最小相对收益 NA。

kept 的有效频率为 0/4，联合方向为 insufficient。相对收益为正的频率数 NA，最差频率 NA，最小相对收益 NA。

只有实际换组的四频联合方向均为 consistent 才支持梯度作为分组依据。这项关联仍受全网联合重训影响。留组道路单列为对照。tables/direction_cohorts.csv 中 C3 按两份完整共享名单在并集上比较，保留者之间的边只核对一致性。无支持的进出边不能用于判断换名额有效。E 联合换表与重训误差独立列证。

## 来源和数据边界

模板提名仅使用训练 seed42 的 A 日期。B 只复核已锁定选择，训练本身见过两部分。历史 E 使用验证选优权重时，分组特征间接依赖历史验证。正式比较始终按角色配对。

- 1h/e 使用 20261208T170949_cb11c8bc_e 的 best_by_inflow，validation selected。
- 2h/e 使用 20261208T170949_925ad5a3_e 的 best_by_inflow，validation selected。
- 30min/e 使用 20261208T170949_d053eed0_e 的 best_by_inflow，validation selected。
- day/e 使用 20261208T170949_c53c3cc0_e 的 best_by_inflow，validation selected。
- 1h/C2 复用同频 C1 的 20261218T222035_7a0407b8_c1，结构及规范槽映射相同。
- 2h/C2 复用同频 C1 的 20261218T222035_2e61277d_c1，结构及规范槽映射相同。
- 30min/C2 复用同频 C1 的 20261218T222035_57f98fbf_c1，结构及规范槽映射相同。
- day/C2 复用同频 C1 的 20261218T222035_35ac175b_c1，结构及规范槽映射相同。

## 复核路径

tables/roads 逐路列出原标签、名额、迁移、代价、冲突与误差。tables/contributions.csv 为分层贡献，tables/matched.csv 仅描述可用 A、B 的总体匹配。预先锁定的配对见 migration_pairs.csv 和 migration_support.csv。gradient_support.csv 列出实际可用轮次与日期。class_conflicts.csv 在重训模型同次查表内比较方向，按有效对加权到日期再按日期平均。C 使用 384 维，ST 使用同 q。单例与无支持分母记 NA。逐路日期重复率为有支持日期中平均 cos_other 为负的比例。regroup_fixed_gradients 仅将固定梯度重分组，跨模板方向优先看共同参照图。

tables/real_updates.csv 记录真实 AdamW 步的损害比例。只替换原表对应组，road_delta 为单路变化，road_delta_over_nodes 与一阶项 vjp_dot_delta 都使用 1406 路分母。ST 双中心化可影响其他类。旧 D96 没有真实更新记录。冲突变化与精度变化分开评价。

tables/details 按频率、来源、阶段组织。训练 probe、逐窗口和逐路矩、支持度、回放与干预回执在各自分片。interventions.json 逐条件列出可用及缺失种子，五份共 128 窗齐全才汇总。分解按均匀网格，命中加权统计另列。缺少移除实验时不能用能量大小判断预测依赖。A56 的小时均值和四频共同有支持格的去均值残差分别计算跨频 ARI。五次采样的总体方差与平均预测偏差平方相加复核 MSE。缺失或失败见 jobs.json、acceptance.json 与 failed 目录，完成分片可复用。按 delivery.json 列出的顺序拼接大文件并核对每片及整体字节数和 SHA-256。

## 失败及未解锁任务

- 1h/Full/gradient/10/B failed ValueError("{'context': (('Full', 10, 2009, 'inflow'), 'raw'), 'max_abs': 8.344650268554688e-06, 'relative': 1.5228685933166975e-06, 'atol': 1e-06, 'rtol': 0.0001}")

本版仍为 partial。32 个训练槽位中 28 个完成训练，4 个采用通过验收的既有训练。审计项 `1h/Full/gradient/10/B` 失败，未完成的输出也已存档。

[查找本批原件和旧提交](../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
