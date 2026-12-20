# GPU1 四专家学习融合

|频率|集合|方案|点数|I|J|对照减学习 I|采样标准差|
|---|---|---|---|---|---|---|---|
|30min|validation|learned|7789240|2.16542|2.17247|0|0|
|30min|validation|equal|7789240|3.34933|3.12186|1.18391|0.00542307|
|30min|validation|class|7789240|2.17038|2.18017|0.00496401|0.000361589|
|30min|validation|road|7789240|2.17236|2.18208|0.00694262|0.000298107|
|30min|validation|schedule|7789240|2.16901|2.17833|0.00359465|0.000135309|
|30min|validation|outside|7789240|6.48039|5.52239|4.31497|0.00555988|
|30min|validation|E|7789240|2.11649|NA|-0.0489289|0.00880893|
|30min|test|learned|9736550|2.55295|2.50181|0|0|
|30min|test|equal|9736550|3.75265|3.47194|1.1997|0.00584476|
|30min|test|class|9736550|2.55769|2.51316|0.00474394|0.000384857|
|30min|test|road|9736550|2.55478|2.50801|0.0018302|0.000331295|
|30min|test|schedule|9736550|2.5553|2.50712|0.00235008|0.000229689|
|30min|test|outside|9736550|7.06955|6.02884|4.51661|0.00575951|
|30min|test|E|9736550|2.44338|NA|-0.109563|0.00349923|
|1h|validation|learned|7789240|2.11249|2.08794|0|0|
|1h|validation|equal|7789240|3.42601|3.20943|1.31351|0.0112581|
|1h|validation|class|7789240|2.11597|2.10007|0.00347515|0.000161003|
|1h|validation|road|7789240|2.11724|2.10068|0.00474503|0.00016784|
|1h|validation|schedule|7789240|2.115|2.09482|0.00250372|0.000206742|
|1h|validation|outside|7789240|6.87341|5.81294|4.76091|0.00506913|
|1h|validation|E|7789240|2.10476|NA|-0.00773593|0.00612608|
|1h|test|learned|9736550|2.48721|2.40181|0|0|
|1h|test|equal|9736550|3.68366|3.42299|1.19645|0.00707151|
|1h|test|class|9736550|2.49283|2.42249|0.00561634|0.000184484|
|1h|test|road|9736550|2.48942|2.41299|0.00220867|0.000171617|
|1h|test|schedule|9736550|2.48947|2.40988|0.00225998|0.000345281|
|1h|test|outside|9736550|7.40252|6.27013|4.91531|0.00885558|
|1h|test|E|9736550|2.43996|NA|-0.0472553|0.00775495|
|2h|validation|learned|7789240|2.16776|2.1348|0|0|
|2h|validation|equal|7789240|3.62677|3.36301|1.45901|0.0149427|
|2h|validation|class|7789240|2.17928|2.17061|0.0115235|0.000474444|
|2h|validation|road|7789240|2.17722|2.16118|0.00946697|0.00034085|
|2h|validation|schedule|7789240|2.17009|2.14437|0.00233294|0.000382142|
|2h|validation|outside|7789240|7.07258|6.0607|4.90483|0.0133026|
|2h|validation|E|7789240|2.13718|NA|-0.0305762|0.0143503|
|2h|test|learned|9736550|2.50114|2.40834|0|0|
|2h|test|equal|9736550|3.83396|3.52339|1.33282|0.0106857|
|2h|test|class|9736550|2.51695|2.45417|0.0158122|0.000542551|
|2h|test|road|9736550|2.51046|2.43451|0.00931618|0.000487682|
|2h|test|schedule|9736550|2.50485|2.42066|0.00370946|0.000333089|
|2h|test|outside|9736550|7.44736|6.3821|4.94623|0.0101832|
|2h|test|E|9736550|2.40941|NA|-0.0917251|0.00868146|
|day|validation|learned|7789240|2.13384|2.10645|0|0|
|day|validation|equal|7789240|3.3901|3.13485|1.25627|0.0126366|
|day|validation|class|7789240|2.15712|2.15415|0.0232813|0.00185752|
|day|validation|road|7789240|2.15623|2.14215|0.0223952|0.00187229|
|day|validation|schedule|7789240|2.13098|2.10745|-0.00286062|0.000443956|
|day|validation|outside|7789240|6.97534|6.00084|4.8415|0.00746463|
|day|validation|E|7789240|2.10627|NA|-0.0275668|0.00313047|
|day|test|learned|9736550|2.38557|2.31512|0|0|
|day|test|equal|9736550|3.62056|3.33517|1.235|0.0103159|
|day|test|class|9736550|2.40224|2.36479|0.0166668|0.00108341|
|day|test|road|9736550|2.39527|2.34253|0.00969699|0.000954138|
|day|test|schedule|9736550|2.39475|2.3283|0.00917816|0.0005006|
|day|test|outside|9736550|7.32876|6.30691|4.94319|0.00647576|
|day|test|E|9736550|2.35481|NA|-0.0307535|0.00808619|

main.csv 按五种采样等权，日期按点数加权。每频率只训练一次。替换融合固定已训练参数，逐点最优使用真值，均不能当作新模型测试成绩。被排除专家的外推只用于检验掩码假设。训练期全量 288 时隙零比例分箱道路数为 <90% 1033、90-99% 53、99-<100% 66、100% 254，见 network.npz。

## CPU2 核验

|来源|目的地|时间|文件|字节|方式|结果|
|---|---|---|---|---|---|---|
|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222920_0f956da2|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222920_0f956da2|2026-12-20T18:50:55|335|3439915692|in_place|verified|
|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_1h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222929_d707a8a4|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_1h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222929_d707a8a4|2026-12-20T18:51:23|335|3440236054|in_place|verified|
|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_2h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222929_d7f5ab85|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_2h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222929_d7f5ab85|2026-12-20T18:51:37|375|6245099394|in_place|verified|
|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_day_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222929_4e28de1a|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/variable_day_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/timee_road4_loo_ffn_softmix_v1/seed_42/20261219T222929_4e28de1a|2026-12-20T18:51:51|375|6245073284|in_place|verified|

## 下一轮决策

- [30min 实测、反例和分母](30min/REPORT.md)　优先复核条件性收益和反例，暂不推广为全局下限。

- [1h 实测、反例和分母](1h/REPORT.md)　优先复核条件性收益和反例，暂不推广为全局下限。

- [2h 实测、反例和分母](2h/REPORT.md)　优先复核条件性收益和反例，暂不推广为全局下限。

- [day 实测、反例和分母](day/REPORT.md)　优先复核条件性收益和反例，暂不推广为全局下限。
