# GPU1 C1078 按原道路对齐复验

批次 `mstt-rep-c1078-aligned-gpu1-v1`。在 `exp/mstt-rep_learning` 使用
[独立配置](../../../MSTT/configs/temporal_mix_e_rep/c1078_aligned.json)。
30min、1h、2h、day 各训练一次 `state_aux_gate_c1078_aligned_v1`。模型种子和训练采样均为 42。
同频旧 C1078 与 TimeE 只读。复用 PosGen96 控制器、映射窗口、正式训练、双角色验收与委托发布。
注册时锁定四个新运行号和八个历史路径，不启动历史队列。

版本 2 的 rank_slots 仅改变初值。按训练目标末步真实流入均值稳定排序，按原节点序编号，
独立槽从完整 Xavier 表取原列，共享槽从第 1078 列取值，列号从零起算。
训练前对账同随机状态重建的 TimeE 和旧 C1078 初始快照。保留原首批梯度检查和六轮快照，
每轮保存真实采样顺序和随机状态摘要。2h 另存内部索引 81 的权重，选轮锁定后才做同轮诊断。
旧版本 1 仍用完整表前缀。旧配置和检查点不迁移。

## 运行和恢复

沿用 GPU1 的 TrafficFlow Conda 环境、DATA、OUTPUT、TMP。用 findmnt 核实 OUTPUT 映射到 CPU2
正式根，TRAFFICFLOW_CPU2_ROOT 和 TRAFFICFLOW_CPU2_OUTPUT_ROOT 均绑定该根。
TRAFFICFLOW_CPU2_MOUNT_SOURCE 为实际导出，TRAFFICFLOW_CPU2_CANONICAL 为服务端完整输出路径。
TRAFFICFLOW_BULK_ROOT 指向同导出的独立暂存目录，沿用已核验的 .trafficflow-scratch。
仅在本次 shell 绑定变量。入口绑定当前工作树及批次。

```bash
bash MSTT/run_c1078_aligned.sh all
bash MSTT/run_c1078_aligned.sh status
bash MSTT/run_c1078_aligned.sh stop
bash MSTT/run_c1078_aligned.sh resume
bash MSTT/run_c1078_aligned.sh resume --repair "$PREVIOUS_EXECUTION_SHA"
bash MSTT/run_c1078_aligned.sh resume --redo 2h/C1078_aligned/replay
bash MSTT/run_c1078_aligned.sh retry "$DELIVERY_KEY"
bash MSTT/run_c1078_aligned.sh verify
```

控制文件在 TMP 下 trafficflow/control/批次，含 registration.json、state.json、status.json、
controller.log、dispatch.jsonl 和 attempts。BULK 下 trafficflow/tasks/运行号保存发布前的进度，
trafficflow/audits/批次/logs 和 evidence 分别保存工作日志和分片。首批至多四卡，
继承物理 UUID 文件锁，首次真实 CUDA 退出后当轮解除并重扫。CPU 阶段不见卡。
重连先核对状态和进程，兼容断点沿用原登记。stop 排空，修复后用原 SHA 迁移，失效的审计用 redo。

CPU2 正式根下训练和单模型审计按实验分开，分别为 training/seed_42/运行号和
audit/c1078_aligned/批次/代次。分频和联合原件在 audits/c1078_aligned/批次/products/report/all/代次。
新正式评分 80 单元，历史 160 单元。另列第 82 轮 10 单元。按种子配对后等权，主角色验证
相对 TimeE 平均差 ≤ +0.010 且最差单频 ≤ +0.020 通过筛查。核验后只提交中文报告和本批索引行。
