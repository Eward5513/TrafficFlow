# GPU4 只读盘点

2026-12-13 21:08:51 至 21:09:01 UTC，用户 tzhang174，主机 gpu4。
实施前工作树和索引干净，分支 `exp/mstt-functional-routing` 与本地 origin 跟踪引用一致，
HEAD 为 `4a51969aeed933d60da37bd8f7fff3d896772106`。历史包含
`dfd3d1ae7ce5834298875c64c2abe251c276b920`、`257167c8a9b11dac9b6f89cb3a77f6cc42c93503`
和 `171b2828ff62a4937af7378e52852ba6f42be7a9`。已有 11 个工作树。
bashrc 默认代码根指向 `/mnt/gpu2Data/tzhang174/worktrees/gpu4`，
即停在 171b282 的 dev/gpu4。本次只在当前命令环境中指定已有功能分支工作树。

|用途|实际路径|
|---|---|
|TRAFFICFLOW_CODE_ROOT|/mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-functional-routing|
|TRAFFICFLOW_DATA_ROOT|/data/tzhang174/trafficflow-local/input/TrafficFlow|
|TRAFFICFLOW_OUTPUT_ROOT|/mnt/cpu2Data/tzhang174/TrafficFlow|
|TRAFFICFLOW_TMP_ROOT|/data/tzhang174/trafficflow-local/tmp|
|机器共享锁|/data/tzhang174/trafficflow-local/tmp/trafficflow/control/gpu_uuid_locks|
|CPU2 历史根|/data/tzhang174/TrafficFlow|
|bashrc Miniforge 入口|/mnt/gpu2Data/tzhang174/env/miniforge3/bin/python|
|激活后的命令|/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python，链接指向同目录 python3.12|

CPU2 的 `10.120.16.205:/data` 在 GPU4 挂载为 `/mnt/cpu2Data`，nfs4。
宿主机 VFS 为 rw,relatime，沙箱视图为 ro。总量 53 TiB，可用 45 TiB。
工作树在 10.7.17.50 导出的 GPU2 存储，可用 3.7 TiB。本机 / 和 /data 分别可用 32 GiB、81 GiB。
CPU2 输出根下可见 v1、v2、v3 审计目录。只读查看了路径、目录和小型元数据，没有试写、展开 NPZ、加载权重或运行项目检查。

CPU affinity 为 0–127。cgroup v2 为 `/user.slice/user-1027.slice/session-123811.scope`。
user.slice 的 cpu.max 为 max 100000，下层未见更小配额，沿途 memory.max 均为 max。
MemTotal 1,584,935,260 KiB，MemAvailable 1,503,167,124 KiB，SwapFree 0。
按四卡配置和当时可用量估算，批次内存预算约 717 GiB，系统保留量至少约 302 GiB。正式执行重新计算。

宿主机 nvidia-smi 显示 8 张 NVIDIA GeForce RTX 4090。沙箱内无法访问驱动。
机器锁目录已有八张卡的锁文件。文件存在不代表正被占用。
进程列表中有 spa8-gpu4 会话及多个 trafficflow 环境的 Python 进程，未干预其调度。
以下是采集时快照，不承诺后续可用性。

|序号|UUID|空闲 MiB|计算 PID|
|---:|---|---:|---|
|0|GPU-b7a5ce3b-a516-ce56-7b7e-85428c9ffbfc|24068|无|
|1|GPU-147c7659-faa8-977d-37bc-111f8d9e4f54|15839|336389|
|2|GPU-fc75bd08-31d3-7718-ee15-3bfdd1a42170|16734|336990|
|3|GPU-6456c0a9-2d05-0751-5258-dd3940c4a738|15838|339090|
|4|GPU-c373d511-afaa-3a81-d6e7-b6f88ba95c52|24074|无|
|5|GPU-94edd888-70e4-213a-4d0f-4aec74cb0211|16731|353773|
|6|GPU-b8750fc3-3071-6bce-c27f-0d411c800b7b|24070|无|
|7|GPU-d3817829-766d-6e6c-2a89-98d1ed8bd4a0|24073|无|

解释器、依赖版本、CUDA 行为、NFS 实际写入、吞吐、数据与历史 SHA 一致性、训练时长和结果均未实测。
