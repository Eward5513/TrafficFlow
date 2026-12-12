# Adaptive0 NID 四频空间表征与道路硬分类审计

范围为 four_frequency_provisional，频率为 30min、1h、2h、day。
完整候选供审阅。第二阶段交付以用户明确选择后生成的 selected_for_stage2 包为准。
ST24+PE8 的下游效果需要第二阶段实验来检验。

## Q1 输入身份与性能

主表征是 `best_checkpoint.pt`，选择规则是验证集流入 MAE。`best_by_loss_checkpoint.pt` 只做敏感性对照。
NID 行顺序同时要求当前图文件彼此一致，以及 checkpoint 的 `graph_sha256` 等于这份图。`run_metadata.json` 里若有 `graph.graph_sha256`，也必须相同。
split 用窗口目录的 `split_manifest.json`，哈希必须等于训练 metadata。评估种子来自配置、checkpoint 和 metadata 里实际写出的字段，彼此一致且为 42–46。对不上的历史参照只让该对照不可用。
- adaptive0_runs: pass。30min=ready, 1h=ready, 2h=ready, day=ready
- training_graph_identity: pass。efeac40434dcfb00241ddd9cdb79614765612f743914dd02070fd72733509d01
- node_order: pass。227e59b1a27d391b61888bcfc4031bfd9d98f3f8d0852707d99dd7ae362eacd5
- adaptive0_width: pass。NID key embedding.node_embedding.weight (1406, 16); adaptive table absent
- consensus_maps: pass。30/30 published
- adaptive0_cluster_shards: pass。120/120 complete
- label_contract: pass。30/30 verified against the shared node mapping
- frequency_pairs: pass。30/30 candidates with six distinct pairs

下表是同频、model seed 42 的五种子无权重平均。Adaptive0 宽度是 64，E 是 96，独立 NID 的 FFN 也不同，差值不能单独归因于去掉 Adaptive32。

| 频率 | 划分 | 参照 | 指标 | Adaptive0 | 参照值 | 差值 | 相对差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1h | validation |  | mae | 1.5064 |  |  |  |
| 1h | validation |  | inflow_mae | 2.2328 |  |  |  |
| 1h | validation |  | outflow_mae | 2.2716 |  |  |  |
| 1h | validation |  | accumulation_start_mae | 0.7577 |  |  |  |
| 1h | validation |  | accumulation_end_mae | 0.7634 |  |  |  |
| 1h | validation |  | inflow_wape | 19.7374 |  |  |  |
| 1h | validation | e | mae | 1.5064 | 1.3859 | 0.1204 | 0.0869 |
| 1h | validation | e | inflow_mae | 2.2328 | 2.1048 | 0.1281 | 0.0608 |
| 1h | validation | e | outflow_mae | 2.2716 | 2.1130 | 0.1586 | 0.0751 |
| 1h | validation | e | accumulation_start_mae | 0.7577 | 0.6608 | 0.0969 | 0.1467 |
| 1h | validation | e | accumulation_end_mae | 0.7634 | 0.6653 | 0.0981 | 0.1475 |
| 1h | validation | e | inflow_wape | 19.7374 | 18.6053 | 1.1321 | 0.0608 |
| 1h | validation | nid_ffn96 | mae | 1.5064 | 1.5821 | -0.0758 | -0.0479 |
| 1h | validation | nid_ffn96 | inflow_mae | 2.2328 | 2.3776 | -0.1448 | -0.0609 |
| 1h | validation | nid_ffn96 | outflow_mae | 2.2716 | 2.4164 | -0.1448 | -0.0599 |
| 1h | validation | nid_ffn96 | accumulation_start_mae | 0.7577 | 0.7644 | -0.0067 | -0.0088 |
| 1h | validation | nid_ffn96 | accumulation_end_mae | 0.7634 | 0.7701 | -0.0067 | -0.0087 |
| 1h | validation | nid_ffn96 | inflow_wape | 19.7374 | 21.0175 | -1.2801 | -0.0609 |
| 1h | validation | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_18805af1: phase=blocked: training_history.json is absent or not continuous, 20261205T032857_19c01824: phase=blocked: training_history.json is absent or not continuous |
| 1h | test |  | mae | 1.6950 |  |  |  |
| 1h | test |  | inflow_mae | 2.5664 |  |  |  |
| 1h | test |  | outflow_mae | 2.6013 |  |  |  |
| 1h | test |  | accumulation_start_mae | 0.8035 |  |  |  |
| 1h | test |  | accumulation_end_mae | 0.8086 |  |  |  |
| 1h | test |  | inflow_wape | 21.3189 |  |  |  |
| 1h | test | e | mae | 1.6950 | 1.5716 | 0.1234 | 0.0785 |
| 1h | test | e | inflow_mae | 2.5664 | 2.4400 | 0.1264 | 0.0518 |
| 1h | test | e | outflow_mae | 2.6013 | 2.4432 | 0.1582 | 0.0647 |
| 1h | test | e | accumulation_start_mae | 0.8035 | 0.6989 | 0.1046 | 0.1497 |
| 1h | test | e | accumulation_end_mae | 0.8086 | 0.7043 | 0.1044 | 0.1482 |
| 1h | test | e | inflow_wape | 21.3189 | 20.2685 | 1.0504 | 0.0518 |
| 1h | test | nid_ffn96 | mae | 1.6950 | 1.7116 | -0.0167 | -0.0097 |
| 1h | test | nid_ffn96 | inflow_mae | 2.5664 | 2.5957 | -0.0293 | -0.0113 |
| 1h | test | nid_ffn96 | outflow_mae | 2.6013 | 2.6350 | -0.0336 | -0.0128 |
| 1h | test | nid_ffn96 | accumulation_start_mae | 0.8035 | 0.8053 | -0.0018 | -0.0023 |
| 1h | test | nid_ffn96 | accumulation_end_mae | 0.8086 | 0.8105 | -0.0018 | -0.0023 |
| 1h | test | nid_ffn96 | inflow_wape | 21.3189 | 21.5623 | -0.2435 | -0.0113 |
| 1h | test | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_18805af1: phase=blocked: training_history.json is absent or not continuous, 20261205T032857_19c01824: phase=blocked: training_history.json is absent or not continuous |
| 2h | validation |  | mae | 1.5333 |  |  |  |
| 2h | validation |  | inflow_mae | 2.2704 |  |  |  |
| 2h | validation |  | outflow_mae | 2.3095 |  |  |  |
| 2h | validation |  | accumulation_start_mae | 0.7729 |  |  |  |
| 2h | validation |  | accumulation_end_mae | 0.7806 |  |  |  |
| 2h | validation |  | inflow_wape | 20.0693 |  |  |  |
| 2h | validation | e | mae | 1.5333 | 1.4089 | 0.1244 | 0.0883 |
| 2h | validation | e | inflow_mae | 2.2704 | 2.1372 | 0.1332 | 0.0623 |
| 2h | validation | e | outflow_mae | 2.3095 | 2.1501 | 0.1594 | 0.0741 |
| 2h | validation | e | accumulation_start_mae | 0.7729 | 0.6729 | 0.1000 | 0.1485 |
| 2h | validation | e | accumulation_end_mae | 0.7806 | 0.6754 | 0.1052 | 0.1557 |
| 2h | validation | e | inflow_wape | 20.0693 | 18.8919 | 1.1774 | 0.0623 |
| 2h | validation | nid_ffn96 | mae | 1.5333 | 1.5936 | -0.0602 | -0.0378 |
| 2h | validation | nid_ffn96 | inflow_mae | 2.2704 | 2.3897 | -0.1194 | -0.0499 |
| 2h | validation | nid_ffn96 | outflow_mae | 2.3095 | 2.4271 | -0.1175 | -0.0484 |
| 2h | validation | nid_ffn96 | accumulation_start_mae | 0.7729 | 0.7757 | -0.0028 | -0.0037 |
| 2h | validation | nid_ffn96 | accumulation_end_mae | 0.7806 | 0.7818 | -0.0012 | -0.0015 |
| 2h | validation | nid_ffn96 | inflow_wape | 20.0693 | 21.1244 | -1.0551 | -0.0499 |
| 2h | validation | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_4dc0e8c8: phase=blocked: training_history.json is absent or not continuous, 20261205T033407_8803e613: phase=blocked: training_history.json is absent or not continuous |
| 2h | test |  | mae | 1.6538 |  |  |  |
| 2h | test |  | inflow_mae | 2.4888 |  |  |  |
| 2h | test |  | outflow_mae | 2.5236 |  |  |  |
| 2h | test |  | accumulation_start_mae | 0.7981 |  |  |  |
| 2h | test |  | accumulation_end_mae | 0.8048 |  |  |  |
| 2h | test |  | inflow_wape | 20.6744 |  |  |  |
| 2h | test | e | mae | 1.6538 | 1.5563 | 0.0976 | 0.0627 |
| 2h | test | e | inflow_mae | 2.4888 | 2.4094 | 0.0794 | 0.0330 |
| 2h | test | e | outflow_mae | 2.5236 | 2.4148 | 0.1088 | 0.0450 |
| 2h | test | e | accumulation_start_mae | 0.7981 | 0.6986 | 0.0995 | 0.1425 |
| 2h | test | e | accumulation_end_mae | 0.8048 | 0.7023 | 0.1025 | 0.1459 |
| 2h | test | e | inflow_wape | 20.6744 | 20.0148 | 0.6596 | 0.0330 |
| 2h | test | nid_ffn96 | mae | 1.6538 | 1.6682 | -0.0144 | -0.0086 |
| 2h | test | nid_ffn96 | inflow_mae | 2.4888 | 2.5185 | -0.0297 | -0.0118 |
| 2h | test | nid_ffn96 | outflow_mae | 2.5236 | 2.5569 | -0.0334 | -0.0130 |
| 2h | test | nid_ffn96 | accumulation_start_mae | 0.7981 | 0.7965 | 0.0016 | 0.0020 |
| 2h | test | nid_ffn96 | accumulation_end_mae | 0.8048 | 0.8007 | 0.0041 | 0.0051 |
| 2h | test | nid_ffn96 | inflow_wape | 20.6744 | 20.9214 | -0.2470 | -0.0118 |
| 2h | test | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_4dc0e8c8: phase=blocked: training_history.json is absent or not continuous, 20261205T033407_8803e613: phase=blocked: training_history.json is absent or not continuous |
| 30min | validation |  | mae | 1.4916 |  |  |  |
| 30min | validation |  | inflow_mae | 2.2162 |  |  |  |
| 30min | validation |  | outflow_mae | 2.2494 |  |  |  |
| 30min | validation |  | accumulation_start_mae | 0.7494 |  |  |  |
| 30min | validation |  | accumulation_end_mae | 0.7512 |  |  |  |
| 30min | validation |  | inflow_wape | 19.5907 |  |  |  |
| 30min | validation | e | mae | 1.4916 | 1.3982 | 0.0934 | 0.0668 |
| 30min | validation | e | inflow_mae | 2.2162 | 2.1165 | 0.0997 | 0.0471 |
| 30min | validation | e | outflow_mae | 2.2494 | 2.1231 | 0.1263 | 0.0595 |
| 30min | validation | e | accumulation_start_mae | 0.7494 | 0.6755 | 0.0739 | 0.1094 |
| 30min | validation | e | accumulation_end_mae | 0.7512 | 0.6777 | 0.0735 | 0.1084 |
| 30min | validation | e | inflow_wape | 19.5907 | 18.7090 | 0.8817 | 0.0471 |
| 30min | validation | nid_ffn96 | mae | 1.4916 | 1.5559 | -0.0643 | -0.0414 |
| 30min | validation | nid_ffn96 | inflow_mae | 2.2162 | 2.3293 | -0.1131 | -0.0485 |
| 30min | validation | nid_ffn96 | outflow_mae | 2.2494 | 2.3680 | -0.1186 | -0.0501 |
| 30min | validation | nid_ffn96 | accumulation_start_mae | 0.7494 | 0.7614 | -0.0121 | -0.0159 |
| 30min | validation | nid_ffn96 | accumulation_end_mae | 0.7512 | 0.7649 | -0.0137 | -0.0179 |
| 30min | validation | nid_ffn96 | inflow_wape | 19.5907 | 20.5902 | -0.9994 | -0.0485 |
| 30min | validation | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_9dc0e1c5: phase=blocked: training_history.json is absent or not continuous, 20261205T032815_7c857163: phase=blocked: training_history.json is absent or not continuous |
| 30min | test |  | mae | 1.6645 |  |  |  |
| 30min | test |  | inflow_mae | 2.5203 |  |  |  |
| 30min | test |  | outflow_mae | 2.5526 |  |  |  |
| 30min | test |  | accumulation_start_mae | 0.7925 |  |  |  |
| 30min | test |  | accumulation_end_mae | 0.7928 |  |  |  |
| 30min | test |  | inflow_wape | 20.9357 |  |  |  |
| 30min | test | e | mae | 1.6645 | 1.5816 | 0.0830 | 0.0525 |
| 30min | test | e | inflow_mae | 2.5203 | 2.4434 | 0.0769 | 0.0315 |
| 30min | test | e | outflow_mae | 2.5526 | 2.4476 | 0.1050 | 0.0429 |
| 30min | test | e | accumulation_start_mae | 0.7925 | 0.7171 | 0.0754 | 0.1051 |
| 30min | test | e | accumulation_end_mae | 0.7928 | 0.7182 | 0.0746 | 0.1038 |
| 30min | test | e | inflow_wape | 20.9357 | 20.2970 | 0.6387 | 0.0315 |
| 30min | test | nid_ffn96 | mae | 1.6645 | 1.6996 | -0.0351 | -0.0206 |
| 30min | test | nid_ffn96 | inflow_mae | 2.5203 | 2.5754 | -0.0551 | -0.0214 |
| 30min | test | nid_ffn96 | outflow_mae | 2.5526 | 2.6123 | -0.0598 | -0.0229 |
| 30min | test | nid_ffn96 | accumulation_start_mae | 0.7925 | 0.8037 | -0.0112 | -0.0140 |
| 30min | test | nid_ffn96 | accumulation_end_mae | 0.7928 | 0.8070 | -0.0142 | -0.0175 |
| 30min | test | nid_ffn96 | inflow_wape | 20.9357 | 21.3938 | -0.4581 | -0.0214 |
| 30min | test | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_9dc0e1c5: phase=blocked: training_history.json is absent or not continuous, 20261205T032815_7c857163: phase=blocked: training_history.json is absent or not continuous |
| day | validation |  | mae | 1.5000 |  |  |  |
| day | validation |  | inflow_mae | 2.2180 |  |  |  |
| day | validation |  | outflow_mae | 2.2548 |  |  |  |
| day | validation |  | accumulation_start_mae | 0.7602 |  |  |  |
| day | validation |  | accumulation_end_mae | 0.7671 |  |  |  |
| day | validation |  | inflow_wape | 19.6060 |  |  |  |
| day | validation | e | mae | 1.5000 | 1.3889 | 0.1111 | 0.0800 |
| day | validation | e | inflow_mae | 2.2180 | 2.1063 | 0.1117 | 0.0530 |
| day | validation | e | outflow_mae | 2.2548 | 2.1150 | 0.1398 | 0.0661 |
| day | validation | e | accumulation_start_mae | 0.7602 | 0.6657 | 0.0946 | 0.1420 |
| day | validation | e | accumulation_end_mae | 0.7671 | 0.6688 | 0.0983 | 0.1470 |
| day | validation | e | inflow_wape | 19.6060 | 18.6187 | 0.9873 | 0.0530 |
| day | validation | nid_ffn96 | mae | 1.5000 | 1.5467 | -0.0467 | -0.0302 |
| day | validation | nid_ffn96 | inflow_mae | 2.2180 | 2.3059 | -0.0880 | -0.0381 |
| day | validation | nid_ffn96 | outflow_mae | 2.2548 | 2.3462 | -0.0915 | -0.0390 |
| day | validation | nid_ffn96 | accumulation_start_mae | 0.7602 | 0.7644 | -0.0042 | -0.0054 |
| day | validation | nid_ffn96 | accumulation_end_mae | 0.7671 | 0.7704 | -0.0034 | -0.0044 |
| day | validation | nid_ffn96 | inflow_wape | 19.6060 | 20.3836 | -0.7776 | -0.0381 |
| day | validation | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_6673e83e: phase=blocked: training_history.json is absent or not continuous, 20261205T055427_0a3d45a4: phase=blocked: training_history.json is absent or not continuous |
| day | test |  | mae | 1.6173 |  |  |  |
| day | test |  | inflow_mae | 2.4335 |  |  |  |
| day | test |  | outflow_mae | 2.4685 |  |  |  |
| day | test |  | accumulation_start_mae | 0.7811 |  |  |  |
| day | test |  | accumulation_end_mae | 0.7860 |  |  |  |
| day | test |  | inflow_wape | 20.2147 |  |  |  |
| day | test | e | mae | 1.6173 | 1.5247 | 0.0925 | 0.0607 |
| day | test | e | inflow_mae | 2.4335 | 2.3548 | 0.0787 | 0.0334 |
| day | test | e | outflow_mae | 2.4685 | 2.3603 | 0.1082 | 0.0458 |
| day | test | e | accumulation_start_mae | 0.7811 | 0.6907 | 0.0903 | 0.1308 |
| day | test | e | accumulation_end_mae | 0.7860 | 0.6931 | 0.0929 | 0.1341 |
| day | test | e | inflow_wape | 20.2147 | 19.5613 | 0.6534 | 0.0334 |
| day | test | nid_ffn96 | mae | 1.6173 | 1.6825 | -0.0653 | -0.0388 |
| day | test | nid_ffn96 | inflow_mae | 2.4335 | 2.5567 | -0.1232 | -0.0482 |
| day | test | nid_ffn96 | outflow_mae | 2.4685 | 2.5935 | -0.1250 | -0.0482 |
| day | test | nid_ffn96 | accumulation_start_mae | 0.7811 | 0.7869 | -0.0058 | -0.0074 |
| day | test | nid_ffn96 | accumulation_end_mae | 0.7860 | 0.7930 | -0.0070 | -0.0088 |
| day | test | nid_ffn96 | inflow_wape | 20.2147 | 21.2385 | -1.0238 | -0.0482 |
| day | test | nid_ffn64 |  |  |  |  | reference_unavailable no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_6673e83e: phase=blocked: training_history.json is absent or not continuous, 20261205T055427_0a3d45a4: phase=blocked: training_history.json is absent or not continuous |

测试划分的行只描述结果，不参与选择。

- adaptive0 30min: ready，run `20261211T225222_42a57aa9`，epoch 82，checkpoint `dd05f91d8ff66eb3eebb01e8e543705e32af9e4f5b629ec87851ec63052fced6`。
- e 30min: ready，run `20261208T170949_d053eed0_e`，epoch 77，checkpoint `2912fbda1c97585f57379ca644d2f66269ded8492ada18278216f4233df5f681`。
- nid_ffn96 30min: ready，run `20261205T132407_79d142ac`，epoch 73，checkpoint `bd752c0e31dad7d8ca043ed59f70e62ad22e96a8c0965d23260fd0d52f9db49b`。
- nid_ffn64 30min: unavailable，run ``，epoch None，checkpoint ``。
- adaptive0 1h: ready，run `20261211T225222_4e6e2c79`，epoch 78，checkpoint `f2d6e91939a52b4b61ddf8caae45266854708efbae969371c9177c6d949207c1`。
- e 1h: ready，run `20261208T170949_cb11c8bc_e`，epoch 87，checkpoint `7810cf8de694dac7060f62e506897f7d4a36983edb86373b6593af2c0be20a17`。
- nid_ffn96 1h: ready，run `20261205T132407_6481fd5d`，epoch 73，checkpoint `69f5157dee7df3176b02ede7491cf977fb9cb29fdca4aab2d8c19c939c791c22`。
- nid_ffn64 1h: unavailable，run ``，epoch None，checkpoint ``。
- adaptive0 2h: ready，run `20261211T232456_9bf33036`，epoch 51，checkpoint `5d86bc14ed0e823f72c58f908cf4d562342ddafc7d9e10e3ab3ccf29fd88d29f`。
- e 2h: ready，run `20261208T170949_925ad5a3_e`，epoch 81，checkpoint `333abb6a64eb2af4747730704b1a33afe3635723f6f9c5483efb3bbe277d19fd`。
- nid_ffn96 2h: ready，run `20261205T132407_50e1b32e`，epoch 73，checkpoint `9e4156be8797cf62b82604d88daa762671e22106496501e4337fd464ca978291`。
- nid_ffn64 2h: unavailable，run ``，epoch None，checkpoint ``。
- adaptive0 day: ready，run `20261211T232456_aeea23ba`，epoch 55，checkpoint `371e72d83033434bd16b546c604fb25072913a4972550ab79ce08f57fa2e0034`。
- e day: ready，run `20261208T170949_c53c3cc0_e`，epoch 87，checkpoint `b93dab92fe9322a5aa1df2bbe1f00ee9cc9de262634f53b482d9f39a26004859`。
- nid_ffn96 day: ready，run `20261205T132407_bfa430ac`，epoch 90，checkpoint `e05a52e598adde1b25d910998ca1af0e1710425eca5ea83d0288966833306420`。
- nid_ffn64 day: unavailable，run ``，epoch None，checkpoint ``。

## Q2 空间表征的谱

representation_spectrum.csv 有 16 行。有效秩定义在 spectrum 表的 effective_rank_definition 列：中心化后奇异值能量份额的指数熵。
- 30min 有效秩 6.5929，stable rank 2.0026，参与率 3.5521。
- 1h 有效秩 6.7351，stable rank 2.0575，参与率 3.6846。
- 2h 有效秩 7.1914，stable rank 2.1838，参与率 4.0246。
- day 有效秩 6.7670，stable rank 2.0925，参与率 3.7650。

## Q3 表征相似性

representation_similarity.csv 有 48 行。比较前核对了道路顺序哈希。顺序不同的来源不会逐元素比较。
- 30min 的两种 checkpoint 选择口径 CKA 1.0000，距离 Spearman 1.0000。
- 1h 的两种 checkpoint 选择口径 CKA 0.9999，距离 Spearman 0.9999。
- 2h 的两种 checkpoint 选择口径 CKA 0.9965，距离 Spearman 0.9941。
- day 的两种 checkpoint 选择口径 CKA 1.0000，距离 Spearman 1.0000。

## Q4–Q5 聚类、K 和稳定性

每个可用 NID 都在原始 16 维上做了 K=2..16。raw 保留模长；row_l2 把非零行除以自身 L2，零范数行留在原点并单独计数，没有做逐维 z-score。
每个候选是 20 次 KMeans（种子 42–61，`n_init=1`，`k-means++`）。代表划分是 inertia 最小的一次，相同 inertia 取较小种子。
主流程计划生成 30 份共识和 120 个 Adaptive0 聚类分片，共 2400 次 KMeans。历史参照和 GPU replay 单独统计。
本轮发布情况：30/30 published。
PCA 只出现在图里，不参与聚类。参照模型的划分只做同频 ARI/NMI，不进入共识矩阵。

没有唯一推荐：`selected=null`。候选覆盖见 QC。
规则：Rank Adaptive0 candidates that pass the screens by cross-frequency representative ARI, then mean draw ARI, then lower Davies-Bouldin, then larger minimum class fraction, then smaller K, then raw before row-L2. Screens: every requested frequency has 20 nonempty draws, minimum class fraction at least the configured threshold, and mean draw ARI at least 0.5. Support is cross-frequency ARI >= 0.5 and mean draw ARI >= 0.7. Against is flow-quantile ARI >= 0.5 or cross-frequency ARI < 0.3 or a class below the size threshold. Support together with against is a conflict, and selected stays null. If the best two screened candidates differ in K or preprocess and their cross-frequency ARI differs by less than 0.05, selected stays null. Test labels are not read.
Pareto 候选（交叉频率 ARI、draw ARI、silhouette、最小类比例越高越好，Davies–Bouldin 越低越好）：raw K=2、raw K=4、raw K=5、row_l2 K=2、row_l2 K=4
支持证据：raw K=7；raw K=8；raw K=9；raw K=10；raw K=11；raw K=13；row_l2 K=5；row_l2 K=6；row_l2 K=8；row_l2 K=9；row_l2 K=10
反对或保留证据：raw K=2: train-inflow quantile partition has ARI >= 0.5；raw K=3: train-inflow quantile partition has ARI >= 0.5；raw K=4: train-inflow quantile partition has ARI >= 0.5；raw K=5: train-inflow quantile partition has ARI >= 0.5；raw K=6: train-inflow quantile partition has ARI >= 0.5；raw K=12: a class is below the size screen；raw K=14: a class is below the size screen；raw K=15: a class is below the size screen；raw K=16: a class is below the size screen；row_l2 K=2: train-inflow quantile partition has ARI >= 0.5；row_l2 K=3: train-inflow quantile partition has ARI >= 0.5；row_l2 K=4: train-inflow quantile partition has ARI >= 0.5
过小类阈值只是筛查，不是证明这个 K 无效。完整排序在 `tables/candidate_summary.csv`。

### 可进一步比较的候选

重点候选为 raw K=4、row_l2 K=5 和 raw K=7。原筛查通过后的稳定性排名也用于展示候选。规模、形状、道路归属和验证误差是供审阅的证据。Stage2 分类由用户明确选择。

### 跨频稳定性

六组代表划分 ARI/NMI 见 tables/partition_agreement.csv。含 day 与其余三对的平均 ARI 用于检查 day 与其他频率的差异。NA 表示缺少可用值。

| 候选 | 原筛查后排名 | 平均 ARI | 最差频率对 | 最差 ARI | 含 day | 其余 | draw ARI | 两频→四频变类比例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw K=4 | 3 | 0.9202 | 30min–day | 0.8871 | 0.9239 | 0.9165 | 0.9894 | 0.0142 |
| row_l2 K=5 | 4 | 0.9117 | 30min–1h | 0.8929 | 0.9206 | 0.9028 | 0.8973 | 0.0206 |
| raw K=7 | 8 | 0.8839 | 30min–1h | 0.8651 | 0.8843 | 0.8836 | 0.7968 | 0.0277 |
| raw K=5 | 1 | 0.9321 | 30min–day | 0.9186 | 0.9336 | 0.9305 | 0.8606 | 0.0206 |
| row_l2 K=4 | 2 | 0.9231 | 1h–day | 0.9060 | 0.9167 | 0.9294 | 0.8246 | 0.0192 |

历史报告共核对 30/30 份节点顺序一致的地图。对齐后的成员保留、流入、流出及曲线变化在 tables/two_vs_four_class_changes.csv。

#### raw K=4

- **规模分类证据**给出类规模 [403, 402, 155, 446]，训练流入分位 ARI 为 0.6410。
- **道路归属稳定性**来自 80 个 draw 的经验一致率，均值为 0.9854。一致率 <0.5 有 7 条，等于 0.5 有 1 条，不超过 0.5 有 8 条，全部 draw 一致有 1308 条，全频代表均匹配共识有 1325 条。
- **形状分类证据**在 12 对可比类/日型中，有 0 对均流相差至多 20%，且早晚峰排序相反。
  - 最低形状 Pearson 为 0.9581，这对类别的相对均流差为 0.9972。
- **低流量类别**中，平均流入最低的类为 3，446 条道路，均流 0.0713，其中 254 条为零均流。零均流曲线的形状相关记为空。
- **两频历史对照**的 ARI 为 0.9626，NMI 为 0.9427，变类 20 条。
- **五种子配对验证误差**覆盖 ["1h", "2h", "30min", "day"]，每类误差及全网分母见 Q7。

#### row_l2 K=5

- **规模分类证据**给出类规模 [254, 270, 145, 289, 448]，训练流入分位 ARI 为 0.4547。
- **道路归属稳定性**来自 80 个 draw 的经验一致率，均值为 0.9327。一致率 <0.5 有 14 条，等于 0.5 有 0 条，不超过 0.5 有 14 条，全部 draw 一致有 490 条，全频代表均匹配共识有 1291 条。
- **形状分类证据**在 20 对可比类/日型中，有 2 对均流相差至多 20%，且早晚峰排序相反。
  - rest 类 0/2 的日均流量为 27.4423/22.9877，早晚峰比 0.9212/1.7278，形状 Pearson 0.9176。
  - work 类 0/2 的日均流量为 28.1769/23.4200，早晚峰比 0.9000/1.8729，形状 Pearson 0.8871。
- **低流量类别**中，平均流入最低的类为 4，448 条道路，均流 0.0717，其中 254 条为零均流。零均流曲线的形状相关记为空。
- **两频历史对照**的 ARI 为 0.9560，NMI 为 0.9400，变类 29 条。
- **五种子配对验证误差**覆盖 ["1h", "2h", "30min", "day"]，每类误差及全网分母见 Q7。

#### raw K=7

- **规模分类证据**给出类规模 [215, 216, 130, 83, 195, 127, 440]，训练流入分位 ARI 为 0.4829。
- **道路归属稳定性**来自 80 个 draw 的经验一致率，均值为 0.8538。一致率 <0.5 有 61 条，等于 0.5 有 4 条，不超过 0.5 有 65 条，全部 draw 一致有 431 条，全频代表均匹配共识有 1222 条。
- **形状分类证据**在 42 对可比类/日型中，有 2 对均流相差至多 20%，且早晚峰排序相反。
  - rest 类 0/2 的日均流量为 22.0847/22.2458，早晚峰比 0.9166/1.8128，形状 Pearson 0.9018。
  - work 类 0/2 的日均流量为 22.9694/22.6814，早晚峰比 0.8911/1.9764，形状 Pearson 0.8675。
- **低流量类别**中，平均流入最低的类为 6，440 条道路，均流 0.0542，其中 254 条为零均流。零均流曲线的形状相关记为空。
- **两频历史对照**的 ARI 为 0.9499，NMI 为 0.9336，变类 39 条。
- **五种子配对验证误差**覆盖 ["1h", "2h", "30min", "day"]，每类误差及全网分母见 Q7。

#### raw K=5

- **规模分类证据**给出类规模 [165, 366, 289, 141, 445]，训练流入分位 ARI 为 0.5781。
- **道路归属稳定性**来自 80 个 draw 的经验一致率，均值为 0.9334。一致率 <0.5 有 9 条，等于 0.5 有 1 条，不超过 0.5 有 10 条，全部 draw 一致有 707 条，全频代表均匹配共识有 1327 条。
- **形状分类证据**在 20 对可比类/日型中，有 0 对均流相差至多 20%，且早晚峰排序相反。
  - 最低形状 Pearson 为 0.9534，这对类别的相对均流差为 0.9977。
- **低流量类别**中，平均流入最低的类为 4，445 条道路，均流 0.0737，其中 254 条为零均流。零均流曲线的形状相关记为空。
- **两频历史对照**的 ARI 为 0.9553，NMI 为 0.9335，变类 29 条。
- **五种子配对验证误差**覆盖 ["1h", "2h", "30min", "day"]，每类误差及全网分母见 Q7。

#### row_l2 K=4

- **规模分类证据**给出类规模 [372, 291, 289, 454]，训练流入分位 ARI 为 0.6800。
- **道路归属稳定性**来自 80 个 draw 的经验一致率，均值为 0.9010。一致率 <0.5 有 15 条，等于 0.5 有 1 条，不超过 0.5 有 16 条，全部 draw 一致有 603 条，全频代表均匹配共识有 1323 条。
- **形状分类证据**在 12 对可比类/日型中，有 0 对均流相差至多 20%，且早晚峰排序相反。
  - 最低形状 Pearson 为 0.9709，这对类别的相对均流差为 0.9969。
- **低流量类别**中，平均流入最低的类为 3，454 条道路，均流 0.0835，其中 254 条为零均流。零均流曲线的形状相关记为空。
- **两频历史对照**的 ARI 为 0.9529，NMI 为 0.9323，变类 27 条。
- **五种子配对验证误差**覆盖 ["1h", "2h", "30min", "day"]，每类误差及全网分母见 Q7。

与流量分位高度一致会限制对超出流量规模规律的解读。共享时空嵌入的候选资格沿用原筛查。

## Q6 训练过程

- adaptive0:30min 有 0/100 个 epoch 的 NID 表。
- adaptive0:1h 有 0/100 个 epoch 的 NID 表。
- adaptive0:2h 有 0/100 个 epoch 的 NID 表。
- adaptive0:day 有 0/100 个 epoch 的 NID 表。
逐 epoch NID 没有可用覆盖。两个最优 checkpoint 的相似性仅衡量选择规则的敏感性。

## Q7 交通语义和重建难度

训练集画像只使用各频 Adaptive0 已核验且彼此相同的 train 日期，每个目标文件只计一次。日历只提供这些日期的 `arranged_rest`，不用日历自己的 train 清单，也不从验证或测试补日期。
类均值曲线先取该日型、该通道的 `[288, 1406]`，再取类内道路，得到 `[288]`。峰时、峰谷差和早晚峰都按这个 slot 轴。
`tables/class_diurnal_curves.csv` 的 `raw_mean` 是原尺度类均值，`scale_free_mean` 是这条类均值曲线除以它自己的日内均值。这是流量规模被拿掉之后的类平均形状。
`shape_dispersion_work_inflow` 是另一件事：每条路先除以自己的日内均值，再在每个 slot 上计算道路之间的标准差，最后对 slot 取平均。零均值的路不进入这个离散度。它回答类内形状是否整齐，不回答类之间谁的流量更大。
训练流入等频分位在 `tables/flow_quantile_reference.csv` 和同一张日内曲线表里。ARI 高只说明学到的类和按流量分组很像，不是因果。
CV 用总体标准差除以均值；均值为 0 时 CV 记为空。
图是有向的：`adjacency[u, v] = 1` 表示从 u 到 v。同/跨类比例只统计出边。`r_nodes.speed` 是静态速度属性，不是观测速度；观测速度这次没有可用的全量通道。
核验训练日 ['2023_04_01', '2023_04_02', '2023_04_03', '2023_04_04', '2023_04_05', '2023_04_06', '2023_04_07', '2023_04_08', '2023_04_10', '2023_04_11', '2023_04_12', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_16', '2023_04_17', '2023_04_18', '2023_04_19', '2023_04_20', '2023_04_21']，实际使用 ['2023_04_01', '2023_04_02', '2023_04_03', '2023_04_04', '2023_04_05', '2023_04_06', '2023_04_07', '2023_04_08', '2023_04_10', '2023_04_11', '2023_04_12', '2023_04_13', '2023_04_14', '2023_04_15', '2023_04_16', '2023_04_17', '2023_04_18', '2023_04_19', '2023_04_20', '2023_04_21']，缺失 []，工作日 14，休息日 6。
类别画像在 `class_traffic_profiles.csv`，行里有类大小、分位数、实际工作日/休息日天数和类内形状离散，不只是均值。
同 K 的训练流入等频分位是固定规则参照。它和学到的分类的 ARI 高，只说明两者很像按流量分组，不是因果，也不保证下游有效。
验证误差在 `tables/class_error_profiles.csv`：每个 seed 先按道路和状态累加绝对误差、有符号误差、低估/高估和分母，再按类汇总。pooled 行只在 42–46 全部可用时把这些和加起来再相除。全网口径在 `tables/class_error_network.csv`，不写进类别行。
同频 E 的配对在 `tables/class_error_pairs.csv`。两边都要有验证归档，道路顺序一致，并用 `sample_index`、split 日期、`window_start_slot`、`target_slot` 对齐；日期来自验证 split 的日期顺序，不用 weekday 当唯一日期。对齐后的真值不一致就舍弃该 seed。没有用测试集补齐。

## Q8–Q10 逐道路标签、共识和交付

每个 K 和每种预处理单独累加共归属：频率内部对全部 draw 等权，然后频率之间等权。不同 K 的矩阵没有混合。
距离是 `1-S` 的 average-linkage，切成正好 K 类，再按类内最小 node_index 重编号。
每条道路都有一个确定的 `class_id`。没有未分类、软路由，也不会按样本重新随机分类。
在后续训练里，这个 `class_id` 是道路的静态属性：同一个 node 在所有 batch、时间和渗透率上用同一个类。
以后的时间 ID 仍是 E 的 `24*day_type+hour`。这一轮没有实现类别和时刻的交互参数。
稳定性是经验一致率，不是校准概率。单例的类内共归属和 margin 是空值。
`representative_frequencies_agree` 表示各频率代表划分在 Hungarian 对齐后的标签彼此相同，即使这个共同标签不是共识类。`representatives_match_consensus` 才表示每个频率的代表标签都等于共识类。
本轮已通过候选核验 30 份。每份完整地图覆盖节点 0..1405，类编号为 0..K−1。
机器可读推荐是 `selected=null`。
已发布地图的不稳定或边界道路数（按各自清单）最小 7，最大 283。
四频候选的每频权重为 1/4。选择阶段核对完整 QC、输入身份、节点映射及 CSV/NPY 哈希。

## GPU 干预

- 30min（物理 GPU 1） 为 complete。
- 1h（物理 GPU 2） 为 complete。
- 2h（物理 GPU 3） 为 complete。
- day（物理 GPU 4） 为 complete。
完成 4/4 个频率。随机对照均值只统计有效配对。
- 30min raw K=4 class_permutation 流入 MAE 变化 1.5654。
- 30min raw K=4 class_center 流入 MAE 变化 0.8877。
- 30min row_l2 K=5 class_permutation 流入 MAE 变化 1.6237。
- 30min row_l2 K=5 class_center 流入 MAE 变化 0.8264。
- 30min raw K=7 class_permutation 流入 MAE 变化 0.9461。
- 30min raw K=7 class_center 流入 MAE 变化 0.5254。
- 30min raw K=4 random_permutation_mean 流入 MAE 变化 6.1863。
- 30min raw K=4 random_center_mean 流入 MAE 变化 5.2902。
- 30min row_l2 K=5 random_permutation_mean 流入 MAE 变化 6.3553。
- 30min row_l2 K=5 random_center_mean 流入 MAE 变化 5.2901。
- 30min raw K=7 random_permutation_mean 流入 MAE 变化 6.1040。
- 30min raw K=7 random_center_mean 流入 MAE 变化 5.2939。
- 1h raw K=4 class_permutation 流入 MAE 变化 1.6187。
- 1h raw K=4 class_center 流入 MAE 变化 1.0002。
- 1h row_l2 K=5 class_permutation 流入 MAE 变化 1.5348。
- 1h row_l2 K=5 class_center 流入 MAE 变化 0.9291。
- 1h raw K=7 class_permutation 流入 MAE 变化 0.9746。
- 1h raw K=7 class_center 流入 MAE 变化 0.6217。
- 1h raw K=4 random_permutation_mean 流入 MAE 变化 6.1675。
- 1h raw K=4 random_center_mean 流入 MAE 变化 5.3110。
- 1h row_l2 K=5 random_permutation_mean 流入 MAE 变化 6.1980。
- 1h row_l2 K=5 random_center_mean 流入 MAE 变化 5.3074。
- 1h raw K=7 random_permutation_mean 流入 MAE 变化 6.1242。
- 1h raw K=7 random_center_mean 流入 MAE 变化 5.3125。
- 2h raw K=4 class_permutation 流入 MAE 变化 1.6518。
- 2h raw K=4 class_center 流入 MAE 变化 1.0614。
- 2h row_l2 K=5 class_permutation 流入 MAE 变化 1.5779。
- 2h row_l2 K=5 class_center 流入 MAE 变化 0.9014。
- 2h raw K=7 class_permutation 流入 MAE 变化 0.9767。
- 2h raw K=7 class_center 流入 MAE 变化 0.5791。
- 2h raw K=4 random_permutation_mean 流入 MAE 变化 5.9904。
- 2h raw K=4 random_center_mean 流入 MAE 变化 4.8417。
- 2h row_l2 K=5 random_permutation_mean 流入 MAE 变化 5.8799。
- 2h row_l2 K=5 random_center_mean 流入 MAE 变化 4.8461。
- 2h raw K=7 random_permutation_mean 流入 MAE 变化 5.8043。
- 2h raw K=7 random_center_mean 流入 MAE 变化 4.8458。
- day raw K=4 class_permutation 流入 MAE 变化 1.6057。
- day raw K=4 class_center 流入 MAE 变化 1.0266。
- day row_l2 K=5 class_permutation 流入 MAE 变化 1.5413。
- day row_l2 K=5 class_center 流入 MAE 变化 0.9416。
- day raw K=7 class_permutation 流入 MAE 变化 0.9823。
- day raw K=7 class_center 流入 MAE 变化 0.6154。
- day raw K=4 random_permutation_mean 流入 MAE 变化 6.3084。
- day raw K=4 random_center_mean 流入 MAE 变化 4.9925。
- day row_l2 K=5 random_permutation_mean 流入 MAE 变化 6.4332。
- day row_l2 K=5 random_center_mean 流入 MAE 变化 4.9897。
- day raw K=7 random_permutation_mean 流入 MAE 变化 6.1808。
- day raw K=7 random_center_mean 流入 MAE 变化 4.9942。
中心替换是冻结 NID 的干预证据。第二阶段保留可训练的 NID16。

## 阻塞与限制

# 阻塞

没有阻塞项。

## 不可判定的参照

- nid_ffn64 30min: no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_9dc0e1c5: phase=blocked: training_history.json is absent or not continuous, 20261205T032815_7c857163: phase=blocked: training_history.json is absent or not continuous
- nid_ffn64 1h: no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_18805af1: phase=blocked: training_history.json is absent or not continuous, 20261205T032857_19c01824: phase=blocked: training_history.json is absent or not continuous
- nid_ffn64 2h: no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_4dc0e8c8: phase=blocked: training_history.json is absent or not continuous, 20261205T033407_8803e613: phase=blocked: training_history.json is absent or not continuous
- nid_ffn64 day: no complete 100-epoch run under /mnt/cpu2Data/tzhang174/TrafficFlow: 20261205T021805_6673e83e: phase=blocked: training_history.json is absent or not continuous, 20261205T055427_0a3d45a4: phase=blocked: training_history.json is absent or not continuous

测试集指标只在 Q1 里描述，没有用来选 K、做预处理、选 checkpoint、挑干预窗口或改任何超参数。
