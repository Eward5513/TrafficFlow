# GPU4 机器情况与部署路径

只读采集时间为 2026-12-12 15:46–16:00 UTC。主机 `gpu4`，用户 `tzhang174`。
固定目录 `/mnt/gpu2Data/tzhang174/worktrees/gpu4`，分支 `dev/gpu4`。
修改前 HEAD 为 `ee309d787e4869d7f9617cf7c6e74fa36d7469ce`，与给定快照一致，工作树和暂存区干净。

## 环境与硬件

`.bashrc` 中 Miniforge 解释器 `/mnt/gpu2Data/tzhang174/env/miniforge3/bin/python` 通过
conda shell.bash activate 激活 `/mnt/gpu2Data/tzhang174/env/trafficflow`。
当前 `command -v python` 为该环境的 `bin/python`，软链接解析为 `bin/python3.12`。
下方四个根目录与当前环境、筛选出的 shell 配置一致。未执行解释器，未核实 PyTorch、CUDA 软件包及解释器补丁版本。

宿主机 15:46:18 的 nvidia-smi 显示 8 张 NVIDIA GeForce RTX 4090，每张总显存 24564 MiB。空闲情况只代表这一时刻。沙箱内无法连接 NVIDIA 驱动，下面记录来自宿主机。

|序号|UUID|空闲 MiB|计算 PID|
|---:|---|---:|---|
|0|GPU-b7a5ce3b-a516-ce56-7b7e-85428c9ffbfc|24068|无|
|1|GPU-147c7659-faa8-977d-37bc-111f8d9e4f54|24074|无|
|2|GPU-fc75bd08-31d3-7718-ee15-3bfdd1a42170|24073|无|
|3|GPU-6456c0a9-2d05-0751-5258-dd3940c4a738|24073|无|
|4|GPU-c373d511-afaa-3a81-d6e7-b6f88ba95c52|24074|无|
|5|GPU-94edd888-70e4-213a-4d0f-4aec74cb0211|23259|3703189|
|6|GPU-b8750fc3-3071-6bce-c27f-0d411c800b7b|24070|无|
|7|GPU-d3817829-766d-6e6c-2a89-98d1ed8bd4a0|1072|141270|

Xeon Platinum 8375C，128 个在线逻辑核，当前 affinity 为 0–127。
cgroup v2 路径为 `/user.slice/user-1027.slice/session-121168.scope`，
user.slice 的 cpu.max 为 `max 100000`，下级未见更小配额，沿途 memory.max 均为 max。
MemTotal 1584935260 KiB（约 1511.5 GiB），MemAvailable 1499840740 KiB（约 1430.4 GiB）。
SwapTotal 8388604 KiB，SwapFree 4 KiB。预算不计 swap。
按当时限制，总线程预算 96，进程缓存上限 128 GiB，批次上限 512 GiB，内存余量至少约 302.3 GiB。正式运行重新读取 affinity 和 cgroup 的祖先限制与余量。

## 文件系统和数据

|用途|挂载与来源|容量 / 可用|
|---|---|---|
|本机系统盘|/，ext4，/dev/mapper/ubuntu--vg-ubuntu--lv|3.3 TiB / 32 GiB|
|GPU4 原始数据与机器锁|/data，ext4，/dev/md124p1|14 TiB / 83 GiB|
|工作树与解释器|/mnt/gpu2Data，nfs4，10.7.17.50:/data|7.3 TiB / 3.7 TiB|
|CPU2 归档|/mnt/cpu2Data，nfs4，10.120.16.205:/data|53 TiB / 46 TiB|

两个本地文件系统当时均未观测到约 16 GiB 的可用量，无法确认此前数值对应的位置或配额。
宿主机看到 CPU2 的 VFS 选项为 rw,relatime，执行沙箱内为 ro。
输出根、training_results_3s、operations 和 audits 的属主及组为 tzhang174，权限 0775。
GPU4 上的 `/mnt/cpu2Data/tzhang174/TrafficFlow` 对应 CPU2 的 `/data/tzhang174/TrafficFlow`。
本次只查元数据，未核实服务端 ACL、配额、实际写入或吞吐量。挂载不符或只读将阻止启动。

输入根下的 `xuancheng26/training_data_3s` 有以下目录和小清单。

- `datasets/variable_{30min,1h,2h,day}_p5_p15/` 各有 dataset_manifest.json、penetration_schedule.json、all_sp_c_normalization.json、all_sp_c_ready.json 和 sampling_seeds/seed_42 至 seed_46。窗口在各 seed 的 `flow/window_data/p5_p15/<split>/<date>/{all_sp_c,all}.npz`。
- 各数据集 `shared/state_normalization.json` 包含本频率的输入参数和共享四通道目标。公共 `shared/target_normalization.json`、`shared/node_mapping.csv`、`shared/physical_definition.json`、`shared/split_manifest.json` 为身份依据。物理版本 independent_fcd_v1，节点 1406，按 manifest 每日 277 个窗口，训练 5540、验证 1108、测试 1385。图位于 `graph/r_graph.npz` 和 `graph/r_nodes.csv`。工作日历位于代码根的 `analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv`。
- 本次未展开 NPZ，未加载权重或核验历史哈希。CPU2 可见历史 operations，包括 mstt_time_decomposition。GPU4 的 TMP_ROOT 当时为空，尚无 trafficflow/control 和 tasks。宿主机进程筛查未发现匹配 MSTT、TrafficFlow 或 scheduler 的运行队列。上述两个计算 PID 的业务归属未核实。旧归档中的 operations/gpu_uuid_locks 不用作 GPU4 机器锁。

## 本轮路径

|用途|GPU4 绝对路径|
|---|---|
|输入|/data/tzhang174/trafficflow-local/input/TrafficFlow/xuancheng26/training_data_3s|
|结果|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/<dataset_id>/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/<experiment_id>/seed_42/<run_id>|
|操作记录|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_auto_functional_routing/timee_afr_v1_gpu4|
|临时文件与第三方缓存|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/operations/mstt_auto_functional_routing/timee_afr_v1_gpu4/temp/<进程标识>|
|审计|/mnt/cpu2Data/tzhang174/TrafficFlow/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/timee_afr_v1_gpu4|
|共享 GPU 锁|/data/tzhang174/trafficflow-local/tmp/trafficflow/control/gpu_uuid_locks/<GPU-UUID>.lock|

## 后续操作

在 GPU4 宿主机的 Bash 中使用以下环境。这里给出的批次名为 `timee_afr_v1_gpu4`，后续命令沿用同一批次。先进入固定工作树。

```bash
export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/worktrees/gpu4
export TRAFFICFLOW_DATA_ROOT=/data/tzhang174/trafficflow-local/input/TrafficFlow
export TRAFFICFLOW_OUTPUT_ROOT=/mnt/cpu2Data/tzhang174/TrafficFlow
export TRAFFICFLOW_TMP_ROOT=/data/tzhang174/trafficflow-local/tmp
export PYTHONDONTWRITEBYTECODE=1
cd "$TRAFFICFLOW_CODE_ROOT"
PY=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
B=timee_afr_v1_gpu4
R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
OPS="$R/operations/mstt_auto_functional_routing/$B"
AUDIT="$R/audits/mstt_auto_functional_routing/$B"
AFR=("$PY" -B -m MSTT.run_auto_functional_routing --batch-id "$B" --max-gpu-jobs 4 --poll-seconds 20)
```

首次启动用下面一条命令。控制器在前台运行，可放在已有的持久终端中。启动检查挂载通过后，日志自动进入 CPU2。

```bash
"${AFR[@]}" --stage all
```

在另一个终端设置上面的变量后查看状态、等待原因、ETA 和日志。

```bash
cat "$OPS/status.json" "$OPS/heartbeat" "$OPS/limits.json"
tail -n 20 "$OPS/scheduler.log" "$OPS/controller.log"
ls -lt "$OPS"/*.log "$OPS/receipts"
tail -n 10 "$OPS/resources.jsonl"
```

暂停派发用下列命令。已有进程会继续执行，控制器等它们结束后以 3 退出。

```bash
touch "$OPS/STOP"
```

控制器退出后恢复同一清单。异常退出且没有 STOP 时直接使用第二条命令。

```bash
if [ -f "$OPS/STOP" ]; then mv "$OPS/STOP" "$OPS/STOP.$(date -u +%s)"; fi
"${AFR[@]}" --resume --stage all
```

需要分阶段补全时单独选用以下命令。finish 仅收尾，audit 接着完成全量与面板审计、汇总和报告，report 仅从现有合格分片和表重新生成报告。

```bash
"${AFR[@]}" --resume --stage finish
"${AFR[@]}" --resume --stage audit
"${AFR[@]}" --resume --stage report
cat "$AUDIT/QC.json" "$AUDIT/BLOCKERS.md" "$AUDIT/REPORT.md"
```
