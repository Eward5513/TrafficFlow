# 时间表示分解

五组 Time16 替换 TOD8+DOW8，四档频率，共 20 个正式训练。Control 复用已完成的 Adaptive32 四频，不重新训练。

调度器是 `MSTT/run_time_decomposition.py --supervise`。它不放在 user systemd service 里。2026-12-08 04:09 和 04:10 的两次退出是 `systemd-oomd` 杀掉 `mstt-time-decomposition.service`（日志原文 `systemd-oomd killed`），dmesg 没有内核 OOM。当时进程在 `user@.service` 下，而该服务被配置为内存压力超过 50% 持续约 30 秒就整组 SIGKILL。后来改到 session scope 的 8 个训练没有再被杀。

标准的 `--supervise` 遇到缺失的 `state.json` 会自动创建 A–E × 四频共 20 个训练任务并继续进入调度，Control 四频不进训练队列；已有的合法状态继续沿用原 run_id、checkpoint 和任务记录。已有的空文件、损坏文件或 jobs 不合法的状态不会被改写或重建，调度器写 `STATUS=blocked` 并给出具体原因。

当前 `RUN_AUDITS = False`：只跑这 20 个训练，不派发 identity、light、decompose、select、report、publish。空闲的卡在同一轮里直接占上，不再等前一个任务跑完第 0 个 epoch。

`KillUserProcesses` 保持默认关闭，所以登出不会杀掉这组进程。主机重启不会自动拉起，需要重新执行 `--supervise`。`STOP` 只停止新派发。

新启动的训练读按日写成的只读 `.npy` 缓存，评估按 batch 累加和已有 MAE 定义相同的均值。已经在跑的 A/B 八个进程被接管，不换初始化顺序。

发布只认 `audit/markers/` 里的完成记录：`identity.json`、24 个 light、24 个 decompose、选中两组各四频的 deep，以及 `report.json`。身份脚本核对 `init_identity.json` 后写 identity marker。报告在身份、24 路 light、24 路分解、选组和 8 个 deep 都在之后才写 report marker 和 `REPORT.md`。

训练没跑完且 `last_checkpoint.pt` 仍包含模型、优化器和 epoch 时，同一 `run_id` 用 `--resume` 继续；best 权重不算训练结束。训练已经结束但缺 validation/test 种子 42–46 的逐 seed 归档时，只派 `MSTT.finish_run`，不重跑 100 个 epoch。归档字段、样本数、窗口索引和 best checkpoint 身份都对得上时直接复用。无法续训也不能收尾的任务记为 blocked，并带上它自己的键，其它独立任务继续。

## CPU2 审计入口

`python -m analysis.mstt_time_decomposition.run_cpu_audit` 是独立入口。必须且只能选 `--startup-check` 或 `--run`。四个根从当前环境读取。CPU2 上预期为：

| 环境变量 | CPU2 路径 | 用途 |
| --- | --- | --- |
| `TRAFFICFLOW_CODE_ROOT` | `/mnt/gpu2Data/tzhang174/worktrees/cpu2` | 代码，以及正式审计落在仓库里的结果 |
| `TRAFFICFLOW_DATA_ROOT` | `/data/tzhang174/TrafficFlow` | 3s 窗口、scaler、划分、节点顺序，只读 |
| `TRAFFICFLOW_OUTPUT_ROOT` | `/data/tzhang174/TrafficFlow` | 通过 `official_parent()` 读取历史训练、checkpoint 和预测归档，只读 |
| `TRAFFICFLOW_TMP_ROOT` | `/data/tzhang174/trafficflow-local/tmp` | 任务入参、子进程日志和其它运行临时文件 |

协调进程使用 `/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python`。子进程继承同一组根。正式命令从 code root 执行。`formal_directory()` 指向本轮审计目录；`official_parent()` 仍指向历史训练档案，不改全局输出根。旧的 `light` / `intervene` 默认仍按原设备走；CPU 入口自己把 `device=cpu`、`amp=none`、`allow_tf32=false`、`num_workers=0` 绑进内存里的配置。

`--source-state` 仍是只读消歧。没有源状态时，若 `TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_time_decomposition/state.json` 已存在，用它的 A–E `run_id`；否则只看每个 `seed_42` 父目录的直接子目录。Control 只用 `plan.CONTROLS`。旧 `job.run_dir` 不作为打开路径。

`--startup-check` 保持单进程、单 Torch 线程、单样本：盘点 20 个新增 run 和 4 个 Control、核对四频数据，并对唯一的 A × 30min、validation、采样种子 42 做一次 `predict_with_aux`。不调用 identity、light、decompose、select、deep 或 report。回执在 `TRAFFICFLOW_TMP_ROOT/trafficflow/audits/mstt_time_decomposition_cpu_startup/startup_check.json`。通过时打印 `STARTUP_CHECK_OK` 并退出 0。

```bash
cd "$TRAFFICFLOW_CODE_ROOT"
/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python -u \
  -m analysis.mstt_time_decomposition.run_cpu_audit --startup-check
```

`--run` 由协调进程顺序完成盘点、身份和训练支持。协调进程的 Torch intra-op 为 1。随后用标准库 `subprocess.Popen` 分三批启动，每批一条任务一个进程，这一批全部退出后才启动下一批。CPU2 的 128 核都可以用。下面的进程数和每进程线程数是阶段配置，不检查线程乘积，也不做整机线程总数校验、进程池、有界队列或绑核。

| 阶段 | 任务数 | 同时启动 | 每进程 intra-op |
| --- | ---: | ---: | ---: |
| 盘点、身份、选组、报告 | 1 | 1 | 1 |
| 轻量审计 | 24 | 24 | 5 |
| 时间分解 | 24 | 24 | 5 |
| 深度干预 | 8 | 8 | 15 |

轻量批只读已有预测归档并计算指标和分层误差。归档缺失时盘点失败，不在这 24 路里启动整套 CPU replay。分解批读取 checkpoint。两组按原规则选完后，深度批对选中的两组各四频做真实前向；CPU 批大小仍是 `min(eval_batch_size, 8)`。同一 `(group, frequency)` 的已有结果，只有 checkpoint 身份、公式版本和 marker 都通过时才复用。

每个子进程在导入 Torch / NumPy 前设置 `CUDA_VISIBLE_DEVICES=""`，并把 `OMP_NUM_THREADS`、`MKL_NUM_THREADS` 和 Torch intra-op 设成该批的 5 或 15。inter-op 为 1。OpenBLAS、BLIS、NumExpr、VECLIB 为 1。DataLoader workers 为 0。子进程只写自己的结果和 marker。日志写到 TMP，避免未消费的管道堵住。单条失败时收齐本批退出状态，记下失败键和日志路径，退出非零，不启动后续阶段。协调进程被中断，或只成功启动了一部分子进程时，先回收已启动的子进程，再释放审计锁。

正式结果写入：

`$TRAFFICFLOW_CODE_ROOT/analysis/mstt_time_decomposition/report/cpu2/<audit-id>/`

`--audit-id` 只接受普通目录名。缺省时生成 `cpu2-time-decomposition-YYYYMMDD-NN`，所以原来的 `--run` 仍能单独使用。该目录已经有成功回执时保留原版本，不覆盖。未完成的一轮要显式传入同一个 `--audit-id` 再跑，并沿用原来的锁和缓存校验。中断后留下的旧 `REPORT.md` 不是成功。成功只认报告和 `COMMIT_MANIFEST.json` 复核通过之后写下的 `audit/success.json`。回执写完后打印 `AUDIT_OK` 和仓库相对报告路径。

本轮目录包含 24 个 `audit/light/`、24 个 `audit/decompose/`、8 个 `audit/deep/` 及对应 marker。根上有中文 `REPORT.md`、`selection.json` 和 `COMMIT_MANIFEST.json`。清单给出应提交的仓库相对路径、阶段和文件总量；另加清单本身和 `audit/success.json`。`audit/failure.json` 和 `.coordinator.lock` 留在本地，不进清单。checkpoint、窗口、归档 NPZ、逐样本张量和长日志留在数据盘或 TMP。

已经提交的历史归档仍在 `analysis/mstt_time_decomposition/report/` 根目录，新一轮不写进那个根目录。

训练目录和数据目录只读。各阶段配置、Torch 线程和任务 PID 写在 `audit/runtime.json`。

```bash
cd "$TRAFFICFLOW_CODE_ROOT"
/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python -u \
  -m analysis.mstt_time_decomposition.run_cpu_audit --run \
  --audit-id cpu2-time-decomposition-YYYYMMDD-NN
```

正式入口只负责审计和落盘。结果核对后再单独做本地 Git 提交：按清单逐项核对，提交列出的文件、`COMMIT_MANIFEST.json` 和 `audit/success.json`。不要提交失败记录和锁。不要调用 `publish.py`，它会 fetch、push 和 ls-remote。推到 GitHub 由人在有凭据的主机上做。

## 训练完成与验收

判定只读文件，由 `MSTT/run_contract.py` 提供，控制器 `classify_run`、`MSTT.finish_run` 和训练结尾用同一份。`weights_ready` 状态和两个 best 文件都不能证明训练结束，两个 best 文件从最早几个 epoch 就存在。

- `last_checkpoint.pt` 属于这个 `run_id` 且能读：一律 `--resume` 同一目录继续。epoch 37 的 last 从 38 起，history 到 99 而 last 在 98 从 99 起。last 在 99 时 `next_epoch=100`，训练循环 0 轮，直接进入正式收尾。`recover_uncommitted_best` 在续训加载 last 后执行，暂存的 best 按已提交的 last 安装或丢弃。
- 没有 last：有 `training_finished.json`（只在最后一个 epoch 的 checkpoint 提交后写入）、或完成态元数据、或连续 history 加两个 best 与历史选择一致，才算训练结束。有进展而证据不足记为 blocked 并写明原因；目录没有任何进展按全新任务派发。
- 训练结束后的验收项：两个 best 文件及其 epoch 与 history 选择一致；根目录与 `by_loss/` 的 validation/test 指标和 5 种子采样指标；`checkpoint_comparison.json/.csv` complete；validation/test × 种子 42–46 的归档，best 与 by_loss 各自带自己 checkpoint 的 sha（同 epoch 时 by_loss 复用根目录归档）；`monitoring/summary.json` 为 completed 且 `associations_written` 为 true，并有 associations 输出；最后写 `archive_acceptance.json`，再写 `status: completed`，最后释放 `last_checkpoint.pt`。老的无身份标记归档按旧协议核对字段、行数和窗口索引后接受。
- 收尾只补缺项：同权重捕获直接安装（CPU）；缺哪一方的指标或归档就只评估哪一方；比较文件由两方已保存的指标重建；监控复用 `replay_level4`；只有全部其余项齐全、仅差安装或比较文件时用 CPU，其余走 GPU。已通过的项只读取。重复执行不改动已验收的目录。
- 控制器启动时用同一份判定重新检查旧的 `completed` 任务。通过的记 `accepted`，其余回到续训、收尾或 blocked。规划器只让 `accepted` 的训练生成 light 和 decompose。任务状态里保留逐阶段记录 `stages`、缺项 `missing`、`next_epoch`。

## 重启后的接管

- `running` 的训练或收尾进程按记录的 pid、start ticks 和命令行（`MSTT/train.py` 或 `MSTT.finish_run`，含 run_id 与 dataset）认领；无法认领时按 run 目录证据重新判定，不盲目重派。不占显卡的收尾任务不经过 GPU 握手。
- `running` 的审计任务没有进程句柄时：pid 与 start ticks 与命令一致就继续等待，并重新取得显卡租约；否则以产物为准。产物齐全记完成（publish 要求 `FINAL.json` 加远端 `git ls-remote` 能看到该提交），没有产物则重新排队并计一次尝试，三次后记 blocked。blocked 向下游传播，无关任务继续。
- report 在 identity、24 个 light、24 个 decompose、select 和选中两组各四频的 8 个 deep 全部完成后才放行，publish 只依赖 report。
