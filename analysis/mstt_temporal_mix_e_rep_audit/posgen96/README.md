# GPU1 PosGen96

批次 `mstt-rep-posgen96-gpu1-v1`。以 [独立配置](../../../MSTT/configs/temporal_mix_e_rep/posgen96.json)
锁定同频历史 E、Share96 C0、NIDGen96 B 与 D 的 run ID，直接读取 CPU2 原件和既有清单。
历史 E 的清单核验与新窗口准备并行。回放必须等待两者就绪。历史批次入口不参与本批。

|频率|本批四次独立训练|只读同频历史|
|---|---|---|
|30min|NR、NTR、C750、C1078|E、C0、B、D|
|1h|NR、NTR、C750、C1078|E、C0、B、D|
|2h|NR、NTR、C750、C1078|E、C0、B、D|
|day|NR、NTR、C750、C1078|E、C0、B、D|

每格沿用 Temporal Mix E 的 AllSpC2All 和 100 轮协议，另存验证预测。每频训练 seed 42 的末步真值流入均值按降序稳定排序，
保留零流量道路。核对四段及旧 C0，生成连续单例槽和按成员元组排序的 328 路共享槽。初始表取 E 新抽取 Xavier 的前 752 或
1079 槽。NR 取 NID16 和 RPE8，NTR 再读取每个历史步的原始 TOD8。RPE8 用独立位置种子 43，MLP 用独立 CPU 种子 42。
保留原始 64 维的单次 dropout 和 RoPE。实际首批在裁剪前保存梯度、分支或槽位合计、更新与有效末段尺度。
监控中的 NTR 参考谱取起始槽 0，正式审计按训练日历的逐位置命中次数对生成结果加权。

## 入口与运行

GPU1 使用本机 TrafficFlow 环境。保留 DATA、OUTPUT 和 TMP。用 findmnt 与机器配置复核 CPU2 的 SOURCE、TARGET、
输出根的服务端路径及同导出 scratch。仅在本次 shell 为 TRAFFICFLOW_CPU2_ROOT 和 TRAFFICFLOW_CPU2_OUTPUT_ROOT
绑定 OUTPUT，为 TRAFFICFLOW_CPU2_MOUNT_SOURCE 绑定真实 NFS 导出，TRAFFICFLOW_CPU2_CANONICAL 绑定
服务器及输出根完整路径，TRAFFICFLOW_BULK_ROOT 绑定已核验的同盘暂存根。入口绑定工作树和本批 ID。

```bash
bash MSTT/run_posgen96.sh all
bash MSTT/run_posgen96.sh status
bash MSTT/run_posgen96.sh stop
bash MSTT/run_posgen96.sh resume
bash MSTT/run_posgen96.sh resume --repair "$PREVIOUS_EXECUTION_SHA"
bash MSTT/run_posgen96.sh resume --redo 30min/NR/replay
bash MSTT/run_posgen96.sh retry "$DELIVERY_KEY"
bash MSTT/run_posgen96.sh verify
```

首次登记固定运行号和输出相对路径。all 启动独立控制器，可用 --gpus 进一步收窄物理授权。
控制目录为 TMP 下 trafficflow/control/批次，含 controller.log、registration.json、state.json、status.json、
dispatch.jsonl 和 attempts/。工作日志在 BULK 下 trafficflow/audits/批次/logs。状态含 PID、进程起始时间、
心跳及阶段。训练进度查 BULK 下 trafficflow/tasks/运行号中的训练历史。保护锁在本机公共 gpu_uuid_locks，
每卡按 UUID 先锁再查，交给独立进程组的 worker。CPU 任务屏蔽 CUDA。首批含预留至多 4 卡，
首个已同步实际 CUDA 模块输出的进程组退出且显卡无该 PID 后，持久化解除上限并当轮重新扫描全部授权卡。
每卡无计算进程且可用显存至少 20000 MiB。锁竞争不计尝试。失败保留 token 和日志，跨重启重建租约，
用 stop 排空后按旧 SHA 迁移，兼容断点沿用原 run。仅审计失效用 --redo 更新本节点和下游代次。
重试交付只接受本批记录键。

## 验收和原件

每格独立训练及正式双角色评价后立即发布，CPU2 原位逐文件核对。训练路径为
`datasets/variable_<频率>_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_posgen96_v1_<组名小写>/training/seed_42/<运行号>`，
在同一实验根下用 `audit/posgen96/<批次>/<代次>` 归档单模型审计。联合与分频结果在
`audits/posgen96/<批次>/products/report/all/<代次>`。以上均相对 CPU2 的 xuancheng26/training_results_3s。
清单通过 registry/experiment_delivery/objects/键/verified.json 检索。

每格主辅角色、验证和测试、采样 42–46 共 20 单元。新算 320 个，历史预期 320 个。核对选轮、路径、输入哈希、
日期、起点、目标、道路、真值、观测和预测。原车数回放 atol=1e-4、rtol=1e-5，MAE 绝对差至多 1e-4。
E、C0 和四个新组在主角色每切分固定 128 窗，按原批次前后复查，干预只替换末段。
独立原件的 replay 保存预测、分解与干预，score 保存误差矩、梯度及资源，lookup 保存键与映射。
分频产品把各独立回执、分层统计、差值贡献、三步增益与拼接估计绑定到同一输入。
仅主角色验证集按平均差 ≤ +0.010、最大单频差 ≤ +0.020 筛查。联合验收从矩阵推导评分、探针和回执数，
复核租约、全部原件、报告和索引。只提交本批 Markdown 与索引，不推送。
