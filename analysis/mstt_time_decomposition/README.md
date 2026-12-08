# 时间表示分解

五组 Time16 替换 TOD8+DOW8，四档频率，共 20 个正式训练。Control 复用已完成的 Adaptive32 四频，不重新训练。

调度器是 `MSTT/run_time_decomposition.py --supervise`。它不放在 user systemd service 里。2026-12-08 04:09 和 04:10 的两次退出是 `systemd-oomd` 杀掉 `mstt-time-decomposition.service`（日志原文 `systemd-oomd killed`），dmesg 没有内核 OOM。当时进程在 `user@.service` 下，而该服务被配置为内存压力超过 50% 持续约 30 秒就整组 SIGKILL。后来改到 session scope 的 8 个训练没有再被杀。

`KillUserProcesses` 保持默认关闭，所以登出不会杀掉这组进程。主机重启不会自动拉起，需要重新执行 `--supervise`。`STOP` 只停止新派发。

新启动的训练读按日写成的只读 `.npy` 缓存，评估按 batch 累加和已有 MAE 定义相同的均值。已经在跑的 A/B 八个进程被接管，不换初始化顺序。
