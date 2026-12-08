# 时间表示分解

五组 Time16 替换 TOD8+DOW8，四档频率，共 20 个正式训练。Control 复用已完成的 Adaptive32 四频，不重新训练。

调度器是 `MSTT/run_time_decomposition.py --supervise`。它不放在 user systemd service 里。2026-12-08 04:09 和 04:10 的两次退出是 `systemd-oomd` 杀掉 `mstt-time-decomposition.service`（日志原文 `systemd-oomd killed`），dmesg 没有内核 OOM。当时进程在 `user@.service` 下，而该服务被配置为内存压力超过 50% 持续约 30 秒就整组 SIGKILL。后来改到 session scope 的 8 个训练没有再被杀。

`KillUserProcesses` 保持默认关闭，所以登出不会杀掉这组进程。主机重启不会自动拉起，需要重新执行 `--supervise`。`STOP` 只停止新派发。

新启动的训练读按日写成的只读 `.npy` 缓存，评估按 batch 累加和已有 MAE 定义相同的均值。已经在跑的 A/B 八个进程被接管，不换初始化顺序。

发布只认 `audit/markers/` 里的完成记录：`identity.json`、24 个 light、24 个 decompose、选中两组各四频的 deep，以及 `report.json`。身份脚本核对 `init_identity.json` 后写 identity marker。报告在身份、24 路 light、24 路分解、选组和 8 个 deep 都在之后才写 report marker 和 `REPORT.md`。

训练没跑完且 `last_checkpoint.pt` 仍包含模型、优化器和 epoch 时，同一 `run_id` 用 `--resume` 继续；best 权重不算训练结束。训练已经结束但缺 validation/test 种子 42–46 的逐 seed 归档时，只派 `MSTT.finish_run`，不重跑 100 个 epoch。归档字段、样本数、窗口索引和 best checkpoint 身份都对得上时直接复用。无法续训也不能收尾的任务记为 blocked，并带上它自己的键，其它独立任务继续。
