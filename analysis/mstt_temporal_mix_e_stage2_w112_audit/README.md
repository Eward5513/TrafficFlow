# GPU3 固定分类的 NID32 / D112 四频实验

本批用上一轮 validation inflow 选定的四份单频标签，从头训练四个模型。标签来自同频 Adaptive0 的 NID16。下表对应 [jobs.json](../../MSTT/configs/temporal_mix_e_stage2_w112/jobs.json)，顺序固定。

|频率|dataset_id|package_key|旧 96 run_id|
|---|---|---|---|
|30min|variable_30min_p5_p15|30min/raw/k_5|20261212T092210_083e0eb4|
|1h|variable_1h_p5_p15|1h/raw/k_4|20261212T092211_0a38136a|
|2h|variable_2h_p5_p15|2h/row_l2/k_4|20261212T092212_f8052d00|
|day|variable_day_p5_p15|day/row_l2/k_4|20261212T092212_88c14baa|

每个模型使用 independent_fcd_v1、AllSpC2All、12 步输入重建末步、100 epoch、模型种子与训练采样种子 42。验证和测试各用采样种子 42–46。Value32、NID32、TOD8、JointHour8 合成 80 维 base，经 dropout 后拼 ST24 和 PE8。主干、展平头、守恒投影同步扩宽，四头每头 28 维，FFN 中间层仍为 176。源码推导 K4 / K5 分别为 223192 / 224344 个参数，各增加 58928，运行时还要核验实物。结论限于联合扩宽和单个模型种子。

## 在 GPU3 启动

在可写的 GPU3 主机执行一次。先确保能读到前轮报告 `analysis/mstt_temporal_mix_e_stage2_audit/report/gpu3-stage2-st24-pe8-full/` 的 manifest、传输清单、probes 和结果表。控制器会检查磁盘余量、正式发布目录和 CPU affinity。保留全机 GPU 锁根和外层 CUDA_VISIBLE_DEVICES 限制。

```bash
cd /mnt/gpu2Data/tzhang174/worktrees/gpu3
bash MSTT/run_temporal_mix_e_stage2_w112.sh all
```

[脚本](../../MSTT/run_temporal_mix_e_stage2_w112.sh) 使用 `/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python -u -m MSTT.run_temporal_mix_e_stage2_w112`，设置以下四根，固定 batch-id 为 `gpu3-stage2-nid32-st24-pe8-d112`。all 和 resume 通过 `nohup setsid` 脱离终端，关闭标准输入，标准输出和错误追加到本次独立日志。脚本打印的 launcher PID 可能与控制器不同，以控制目录的 controller.pid 为准。

```bash
export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/worktrees/gpu3
export TRAFFICFLOW_TMP_ROOT=/data/tzhang174/trafficflow-local
export TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_TMP_ROOT/input/TrafficFlow"
export TRAFFICFLOW_OUTPUT_ROOT="$TRAFFICFLOW_DATA_ROOT"
```

输入和发布分别使用上述前缀下的 `xuancheng26/training_data_3s/` 与 `xuancheng26/training_results_3s/`。CPU2 的 `/mnt/cpu2Data/tzhang174/TrafficFlow` 仅作 --source-archive-root。按旧清单过滤输入和 12 个历史来源，校验已有副本，缺件从前轮缓存或 CPU2 补齐。四个分类叶包也可从报告和旧 run 快照恢复，保留旧根 manifest，独立记录 subset.json。默认归档状态为 local_only。有独立可写归档根时可在首次 all 追加 `--archive-target-root <绝对路径>`，归档回执与本机发布分开核验。审计直接读取本机已验收的新 run。

|按顺序执行的阶段|最多进程或复制路数|每路线程|
|---|---:|---:|
|传输|2|1|
|训练、最终评估和发布|2|8|
|公共准备|1|8|
|静态审计|8|6|
|预测重统计|8|6|
|GPU 审计|4|8|
|汇总|1|4|

默认预算 64 核。每 15 秒轮询物理卡 0、1 与外层授权的交集。空出一张即派发，训练每卡一任务，审计每卡至多两模型共享继承的 UUID 锁，每模型顺序执行重放、干预和梯度。训练 batch 16，正式评估 32，GPU 审计 1。每批训练和收尾全部进入终态后才启动审计。缺失历史文件会留下比较缺项，其他可运行来源继续。

## 状态、恢复与分类

```bash
bash MSTT/run_temporal_mix_e_stage2_w112.sh status
bash MSTT/run_temporal_mix_e_stage2_w112.sh stop
bash MSTT/run_temporal_mix_e_stage2_w112.sh resume
bash MSTT/run_temporal_mix_e_stage2_w112.sh report
bash MSTT/run_temporal_mix_e_stage2_w112.sh query --source-id 30min/width112 --split validation --seed 42 --window 0 --node 0
```

- stop 写 STOP，停止派新任务，等待活跃进程结束。待控制器退出再 resume。恢复沿用 settings.json、原 run_id 和资源参数，校验代码、路径和旧清单身份。按已有产物决定续训、收尾或仅发布，已通过身份与文件摘要检查的审计分片可复用。
- report 只复核已有分片和重新汇总。query 按清单读取 CPU2 的固定道路表与全量窗口索引。工作树只更新报告与实验索引，不自动提交。相同频率的 `30min/width112` 和 `30min/stage2_96` 共用标签，分开绑定 checkpoint。可用 `--road-id '道路原始字符串'` 替换 --node。train 限 42，validation / test 可用 42–46。窗口与节点下标从 0 开始，追加 `--end-window 10 --end-node 50` 按左闭右开范围分片导出到临时审计目录的 exports/。每步 q=24×官方休息标记+slot//12，联合类为 48×空间类+q。
- 控制目录为 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_temporal_mix_e_stage2_w112/gpu3-stage2-nid32-st24-pe8-d112/`。查看 controller-*.log、pipeline.json、status.json、state.json、archive.json、pairs/ 和分片状态。重型缓存及审计日志位于同根 `trafficflow/audits/mstt_temporal_mix_e_stage2_w112/<batch-id>/`。
- 报告位于 `analysis/mstt_temporal_mix_e_stage2_w112_audit/report/gpu3-stage2-nid32-st24-pe8-d112/REPORT.md`。coverage.json 区分训练、最终评估与发布、新审计、历史比较、报告和总体完成。QC.json、sources.json、resource_plan.json、manifest.json 与 tables/index.json 用于查缺和追溯。
- 完整目标为 4 个新训练、12 个历史来源、24 个 CPU 权重角色、240 份逻辑归档、4 个新 GPU 模型、20 次完整验证遍历、160 项数值核对、124 个新条件和 80 条梯度窗口。历史 GPU 复用另计。按流入选择主权重，按损失选择辅助权重。每模型 128 条固定验证 probe，20 条梯度窗口来自其中。历史协议不匹配时保留 NA。
- 后台脚本返回仅表示发起启动。以控制器最终状态和 coverage.json 的 overall_complete 为准。完整返回 0，主动停止返回 2，部分报告返回 3。其他错误检查控制器日志与分片状态。
