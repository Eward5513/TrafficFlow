# GPU4 局部观测修正网络

本批次 `timee_local_obs_calibration_144_gpu4_v1` 只训练逐路、逐槽的流入修正器。
[矩阵](../../../MSTT/configs/observation_correction/local_calibration_144.json) 展开为
4 频率 × 6 身份 × 2 特征集 × 3 输出头，预登记组合 I4/F1/R2 和其余组合遵循同一验证协议。
原始 A、观测 C、Temporal Mix E（T）与 AFR 两套专家都冻结。

## 运行

GPU4 的交互式 Bash 读取 `~/.bashrc` 中已有的 trafficflow Conda 环境、输入、CPU2 输出和本机临时根。
工作树是 `/mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-observation-correction`，
分支为 `exp/mstt-observation-correction`。当前工作树未默认配置代码根，进入后按下面方式设置。

```bash
cd /mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-observation-correction
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
B=timee_local_obs_calibration_144_gpu4_v1
R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
OPS="$R/operations/mstt_observation_correction/$B"
LC=(python -B -u -m MSTT.run_local_observation_calibration)
python -B -u -m MSTT.run_local_observation_calibration --stage all --detach --slots-per-gpu 2 --commit-results
```

后台返回 PID、入口日志和状态。重复启动须加 `--resume`。只预检可将首次命令换为
`"${LC[@]}" --stage preflight`，它创建批次，之后用恢复命令。按需执行下列操作。

```bash
"${LC[@]}" --status
tail -n 25 "$OPS/controller.log"
"${LC[@]}" --stop
# 已启动阶段结束、控制器退出后恢复。自动归档 STOP 标志。
"${LC[@]}" --resume --stage all --detach --slots-per-gpu 2 --commit-results
# 每张空闲卡仅跑一个槽
"${LC[@]}" --resume --stage all --detach --slots-per-gpu 1 --commit-results
# 只补归档，或补专家、归档后回放、审计与报告
"${LC[@]}" --resume --stage archive --detach
"${LC[@]}" --resume --stage audit --detach --commit-results
# 只汇总和交付，或只重试交付、提交
"${LC[@]}" --resume --stage report --detach
"${LC[@]}" --resume --stage deliver --detach --commit-results
"${LC[@]}" --resume --stage commit --detach --commit-results
```

单独重试还可使用 prepare、cache_q、fit、selection_lock、test_data、test_q、finish、publish、
replay、baseline。已有匹配收据跳过。缺先决条件返回非零。软停返回 3，有阻断返回 2。
`--commit-results` 仅在本代通过 QC 后本地提交报告和实验索引，回执写入 OPS/commit.json。
不带该选项仍验收 CPU2 原件并更新报告和索引，不自动推送。提交代码和审计时都需保留其他工作树改动。

## 数据、训练与屏障

- 读取 [前批证据](../report/gpu4/timee_obs_correction_gpu4_v1/)，按角色和主权重 SHA 严格加载。
  prepare 只读训练、验证源窗口，test_data 等同频 36 份主权重和验证排名封存后才运行。
  旧日表对 A、T、C 在目标 z 空间、流入新息在输入 z 空间按 atol 1e-6、rtol 1e-5 核验，
  由 r+A 还原的真值绝对容差 1e-6。六通道反标准化与物理新息绝对容差 1e-3。
- 日期、采样与道路顺序来自正式清单，4 月 9 日缺失，4 月 23 日工作。每块 277 槽 × 1406 条道路。
  每频 20、20、25 个训练、验证、测试日块。一个日块的每个点只占一行，保留零值。
  连续字段先在物理空间计算，再按训练采样 42 的 FP64 总体矩标准化，常量映射到零。
  F1 为 A、T、C、实际 X0、预期 q0、X0−q0、C−A、T−A。F2 追加其余五通道的
  X、q、X−q 和均速有效位。计数为零时速度原值为零，速度与差值不参与拟合且标准化后为零。
  只要计数大于零，合法停车零速也参与。日包另留 A/T/C 物理值与隔离的 Y。
- 身份表宽度按 I0 到 I5 依次为 0、8、12、16、20、16。联合时间表索引为日型 × 288 + 目标槽。
  数值映射到 32 维后拼接身份，经过 64、32 维共享 SiLU 隐层。末层零初始化。
  R1 为 T+λ(C−T)，R2 为 T+α(C−A)−β(T−A)，系数独立 clamp(1/3+z,0,1)，R3 为 T+δ。
  主损失等权物理流入 MAE，不截断。第零轮仅核验 H 或 T。每轮 5540 窗打乱，每步 16 窗，
  含尾批 347 次更新。五采样验证逐采样累计误差后等权选择，严格改善才替换，100 轮无早停。
  初始化、CUDA dropout 与窗口 shuffle 各有独立 RNG。last 双缓冲原子切换，恢复从已提交轮次继续。
- 验证锁按 MAE 和任务键排序，常数搜索 0、0.001、…、1 和精确 1/3。finish 从锁定权重复验验证后
  才评分测试，无额外更新。原训练日预测是样本内，原验证集曾供上游选轮，测试日也曾探索。
  报告区分采样 42 迁移诊断与正式五采样指标。测试结果不参与选轮、切点或方案选择。
- AFR-C/E 分别读取 V5 原始投影后流入。历史切点和计数随矩阵保存。缺失时可从已验收同源
  Stack 日包读取截窗前 277 槽的候选。W 用 FP64 取两者间距，零宽单列，等阈值留在下档。
  两套 Q4 分开应用，仅 Q4 与混合策略分别在其余样本退回 T、H。Q 分档失败不阻止全样本任务。

## 运行期与交付

控制器每轮动态发现全部获准 GPU，不设整机用卡数上限。遵守可见设备、可选 `--gpu-uuids`、
本机 `gpu_uuid_locks` 和空卡复查。重回放独占。fit 首槽完成一轮训练和五采样验证后，
检查同一租约、PID、显存峰值与余量，可补第二槽。独占模式和发生 OOM 的卡保持单槽。
子进程继承锁描述符，父进程保留引用直至槽清空且无 CUDA 进程。恢复核对 PID、启动时钟和命令，等待遗留进程。
I/O、GPU 和异常退出按 10、20 秒退避，至多三次。CPU 阶段独立限流，按 affinity、cgroup、
实际内存预留和 I/O 分配。只读映射由同频任务共享，按日有界锁页搬入显存。
CPU2 挂载失效阻断派发和写入，本机仅保留调度控制与锁。

- OPS 下的 status.json、attempts/<阶段>/<键>/<代次>/worker.log、progress.json、failure.json、
  receipts 与 controller_failure.json 用于追溯。训练签名独立于报告。恢复沿用批次和原 run ID。
- 暂存在 `$TRAFFICFLOW_OUTPUT_ROOT/.trafficflow-scratch/$B/trafficflow/tasks/`。
  发布走 task_runtime.publish_result，正式目录为
  `$R/datasets/<dataset>/physical_independent_fcd_v1/MSTT/in_local_calibration_<f1或f2>__out_inflow/p5_p15/<experiment>/training/seed_42/<run>/`。
  CPU2 原位逐文件核对大小与 SHA，保留暂存与完整训练原件。
- `$R/audits/mstt_observation_correction/$B/` 下保留离线包、锁、掩码与审计原件。
  replay 逐模型从正式主权重重放，核对每个归档点。baseline 提供一次性共用源与 Q 分档，
  audit 计算动作、方向、净收益、组内及全网恒等式。报告与部分阻断清单交付到
  `analysis/mstt_observation_correction/report/gpu4/<批次>/<代次>/`。
  CPU2 原件按 artifact_manifest.json 逐文件验证，生成版 QC 与交付回执分开保留。训练原件、输入和权重不进入 Git。
