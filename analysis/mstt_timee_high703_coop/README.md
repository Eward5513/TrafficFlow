# GPU4 · TimeE-High703-Coop5-30min

[固定身份与目标](../../MSTT/configs/timee_high703_coop.json)只对应宣城 3 秒、30min、5%–15%。
T 取 Temporal Mix E 第 78 轮，S 取从头训练的 High703 第 41 轮。两端都使用全路输入。
责任路按训练期均值稳定排序，同值保留原索引，前五个十分位为 L，后五个为 H。
每个 J 为投影后物理四状态 MAE 加 0.5 倍投影前 MAE。F 在 H 对两个输出字段分别等权平均后求 J。

| 组 | 目标 | T |
|---|---|---|
| A | T 全路 + S 高半 | 训练 |
| B | F | 冻结为原始 T，保持 eval |
| C | 半权 T 低半 + 半权 F | 训练 |
| D | A + F | 训练 |
| E | A + F | 只对 F 中的两个 T 输出截断梯度 |

两个 AdamW 分别裁剪，所有梯度就绪后更新。模型种子 42，分支 CUDA Philox 起始偏移分别为 0 和 2^52，
原生加载顺序使用独立的种子 42 生成器。激活重算保留随机状态。前五轮预热，余弦周期五轮，
warmup_prefix 开启，轮初使用步 0–9，第六轮达到峰值。配对监控保留全部更新的损失和裁前范数，
第 1、5、10 轮首批保留分模块探针，冲突率仅在两项梯度都非零的坐标中统计。
每轮保留完整配对和验证流入，按未修正全网 EQ 选主轮，按各自验证总目标选副轮，均取最早最小。
额外在第 0 轮只验证，另列可回退选轮。测试仅读取主最佳配对。

## 启动和接管

在已获执行授权的 GPU4 功能路由工作树，核对 Git 分支、父版本、进程、共享 UUID 锁、挂载和本机环境。
BASE 是已核对的远端与本地起始 SHA。按系统配置核实 NFS 导出后设置 CPU2 根和导出源。
保留本机 CUDA 可见范围。下列命令在同一环境执行，只有首次使用 start。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset TRAFFICFLOW_RESULT_REL MSTT_AFR_DIRECT
export CTL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_high703_coop5_30min_v1"
mkdir -p "$CTL"
export BASE
tmux -L coop5 new-session -d -s coop5 'python -B -u -m MSTT.run_timee_high703_coop start --baseline "$BASE" > "$CTL/controller_$(date -u +%Y%m%dT%H%M%S).log" 2>&1'
python -B -m MSTT.run_timee_high703_coop status
python -B -u -m MSTT.run_timee_high703_coop resume
python -B -u -m MSTT.run_timee_high703_coop resume --compatible-from "$PREVIOUS_CODE_SHA"
```

state.json 保存批次、根目录、原始代码、任务路径、同一时刻的预留及 PID 启动时钟。恢复前检查控制器、锁、
工作进程与退出记录。仅在确认已有产物仍兼容后用前次 SHA 接管。resume.pt 同时保存两端、优化器、
调度、随机流、顺序和已完成步数。完整验证后只续归档，开放测试后禁止更新模型。
所有大文件都在 CPU2，scratch 下 mapped 为本批共享只读缓存。遥测与 worker 日志在同一暂存目录。
本地只保留控制信息、原物理 UUID 锁和小型退出回执。

每约两秒采样，优先空卡。首个用卡退出只记录阶段切换，整个流程上限均为三张。
共享需要已有相同设备的完整双模型探针及验证峰值，并且所有驻留进程有经过核实、覆盖后续阶段的显存上界。
如有可靠作业记录，可在控制目录 resident_bounds.json 按 UUID、PID 关联 ticks、inclusive_peak_mib、
authorized、all_phases、evidence 与 sha256。不能用近期平稳代替峰值上界。扣除增长量、本批预计峰值和
2048 MiB 余量后仅接受正余额，按近期平均利用率升序、保守余额降序派发。锁内重查，交接后仅关闭父 FD。

## 联合审计与交付

validation 和 test 各组逐日逐抽样存同点 T、S，尾轴为投影后／前和流入、流出、期初、期末。
联合 seal 保留验证加权中位数与四折、原始 R2 系数、先验来源、同轮参数与替换、验证排序。
opening.json 绑定 freeze.json，CPU2 回执验真后才可读测试数组。score 保留全部测试方案。
两阶段 points 内 p 按 methods 顺序保存连续流入和最终下界，其他三状态由两端四状态和固定系数确定。
stats.json 中收益为参照减候选，dimensions.npz 给原道路及小时误差。严重误差以 10 辆为界。
review 从正式训练预测、历史对齐物和同点键独立复核加权中位数、逐点值与块均值。

控制器 verified 后审阅 scratch 下 tables.md，写入同目录 reviewed.md 中文结论。只向当前工作树
交付报告及本批实验索引行，逐项确认差异和大小后人工本地提交，再运行 confirm 验收 18 份回执。
命令不会自动提交或推送。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -m MSTT.run_timee_high703_coop deliver
python -B -m MSTT.run_timee_high703_coop confirm
```
