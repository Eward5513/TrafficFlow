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

`python -m analysis.mstt_time_decomposition.run_cpu_audit` 是独立入口。必须且只能选 `--startup-check` 或 `--run`。四个根从当前环境读取，不写死机器路径。旧的 `light` / `intervene` 默认仍按原设备走；CPU 入口自己把 `device=cpu`、`amp=none`、`allow_tf32=false`、`num_workers=0` 绑进内存里的配置。

读取优先级：可选 `--source-state` 指向只读的原训练 `state.json`；否则若本机 `TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_time_decomposition/state.json` 已经存在，用它的 A–E `run_id` 消歧。没有源状态时，只看每个 `seed_42` 父目录的直接子目录。Control 只用 `plan.CONTROLS` 里的四个 run_id。旧 `job.run_dir` 不作为打开路径。

`--startup-check` 只盘点 20 个新增 run 和 4 个 Control、核对四频数据路径，并对唯一的 A × 30min、validation、采样种子 42 做一次 `predict_with_aux`。它保持单进程、单 Torch 线程、单样本，不调用 identity、light、decompose、select、deep 或 report。回执写在 `TRAFFICFLOW_TMP_ROOT/trafficflow/audits/mstt_time_decomposition_cpu_startup/startup_check.json`。通过时打印 `STARTUP_CHECK_OK` 并退出 0。

```bash
cd "$TRAFFICFLOW_CODE_ROOT"
/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python -u \
  -m analysis.mstt_time_decomposition.run_cpu_audit --startup-check
```

`--run` 由协调进程先做盘点、`state.json`、身份和训练支持清单。协调进程的 Torch intra-op 固定为 1。然后按三批进程池执行，上一批关闭后才开下一批：

| 阶段 | 任务数 | 同时运行 | 每任务 intra-op | 算子线程预算 |
| --- | ---: | ---: | ---: | ---: |
| 盘点、身份、选组、报告 | 1 | 1 | 1 | 1 |
| 轻量审计 | 24 | 24 | 5 | 120 |
| 时间分解 | 24 | 24 | 5 | 120 |
| 深度干预 | 8 | 8 | 15 | 120 |

轻量和分解都完成后，协调进程按原规则选出两组，再把这 8 条深度干预同时派发。并发数和线程宽度写在代码里，正式命令只有 `--run`。worker 用 `spawn`，初始化时先设 `OMP_NUM_THREADS`、`MKL_NUM_THREADS` 和空的 `CUDA_VISIBLE_DEVICES`，再导入 Torch。OpenBLAS、BLIS、NumExpr、VECLIB 固定为 1，inter-op 固定为 1，DataLoader workers 为 0。每条任务的开始和结束日志带阶段、组、频率和 worker PID。缺件、SHA 不符或 MAE 非有限值时由协调进程写 `audit/failure.json` 并停止，不生成报告。24 路 light、24 路分解和 8 路 deep 都齐全后才打印 `AUDIT_OK`。同一正式目录用文件锁避免两个 `--run` 同时写。

正式目录是 `$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_time_decomposition_cpu`。报告写在该目录的 `report/`，各阶段的固定配置和任务 PID 写在 `audit/runtime.json`。训练目录和数据目录只读。CPU 深度前向批大小是训练 `eval_batch_size` 和 8 的较小值。

```bash
cd "$TRAFFICFLOW_CODE_ROOT"
/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python -u \
  -m analysis.mstt_time_decomposition.run_cpu_audit --run
```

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
