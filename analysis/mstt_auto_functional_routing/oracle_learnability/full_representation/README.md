# GPU4 AFR v4 独立完整表征分类

> 常规交付只在现有报告路径写 Markdown，并更新本工作树的实验索引。原件、清单和 QC 在 CPU2 逐文件核验。原有本地提交选项只覆盖本批报告和索引，不推送。另行明确授权的单批审计数据例外见根目录 AGENTS.md。

**新分类器全参数从头训练，固定的只有原专家与监督。**
协议 `afr_independent_full_representation_v4`。入口是本包的 `__main__.py`。
[本次机器只读盘点](MACHINE_CONTEXT_GPU4.md)记录工作树、挂载和实际资源。下列命令仅供审查并授权后使用。

## 在 GPU4 宿主机设置会话

每次开新 Bash 都执行以下设置。显式激活 bashrc 所用环境，覆盖其旧代码根，保留原机器锁根。
只在确认挂载后创建 OPS、缓存和启动日志。若检查失败，停止启动并排查挂载。

```bash
setup_afr_v4_gpu4() {
  eval "$(/mnt/gpu2Data/tzhang174/env/miniforge3/bin/python -m conda shell.bash activate /mnt/gpu2Data/tzhang174/env/trafficflow)" || return 1
  export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-functional-routing
  export TRAFFICFLOW_DATA_ROOT=/data/tzhang174/trafficflow-local/input/TrafficFlow
  export TRAFFICFLOW_OUTPUT_ROOT=/mnt/cpu2Data/tzhang174/TrafficFlow
  export TRAFFICFLOW_TMP_ROOT=/data/tzhang174/trafficflow-local/tmp
  cd "$TRAFFICFLOW_CODE_ROOT" || return 1
  [ "$(git branch --show-current)" = exp/mstt-functional-routing ] || return 1
  unset CUDA_VISIBLE_DEVICES MSTT_AFR_DIRECT
  export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  PY=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
  B=timee_afr_v4_independent_full_representation_gpu4
  R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
  OPS="$R/operations/mstt_auto_functional_routing/$B"
  AUDIT="$R/audits/mstt_auto_functional_routing/$B"
  G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/gpu4/$B"
  AFR4=("$PY" -B -u -m analysis.mstt_auto_functional_routing.oracle_learnability.full_representation)
  git status --short --branch
  git log -1 --oneline
  findmnt -T "$TRAFFICFLOW_OUTPUT_ROOT" -o TARGET,SOURCE,FSTYPE,VFS-OPTIONS
}
afr_v4_mount_ready() {
  [ "$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o TARGET)" = /mnt/cpu2Data ] &&
  [ "$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)" = 10.120.16.205:/data ] &&
  [ "$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o FSTYPE)" = nfs4 ] &&
  findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o VFS-OPTIONS | grep -Eq '(^|,)rw(,|$)' &&
  [ -w "$TRAFFICFLOW_OUTPUT_ROOT" ]
}
launch_afr_v4_gpu4() {
  afr_v4_mount_ready || return 1
  local temp="$OPS/temp/controller" log="$OPS/launch-$(date -u +%Y%m%dT%H%M%S%NZ).log"
  mkdir -p "$temp" || return 1
  export TMPDIR="$temp" TEMP="$temp" TMP="$temp" XDG_CACHE_HOME="$temp"
  nohup setsid "${AFR4[@]}" "$@" </dev/null >>"$log" 2>&1 &
  local launcher=$!
  disown "$launcher" 2>/dev/null || true
  printf 'launcher=%s log=%s\n' "$launcher" "$log"
}
setup_afr_v4_gpu4
```

## 首次启动和监控

完整后台启动。只有获准独立本地提交结果时保留 `--commit-results`。程序不 push。
启动前用 `git var GIT_AUTHOR_IDENT` 和 `git var GIT_COMMITTER_IDENT` 核对身份。
本机未配置默认身份时，本轮仅在启动进程环境中使用 Codex <codex@localhost>，
通过 GIT_AUTHOR_NAME、GIT_AUTHOR_EMAIL、GIT_COMMITTER_NAME、GIT_COMMITTER_EMAIL 传递。

```bash
if [ ! -e "$OPS/protocol.json" ] && [ ! -e "$AUDIT" ]; then
  launch_afr_v4_gpu4 --stage all --commit-results
else
  cat "$OPS/status.json"
fi
```

用另一个终端重新设置会话并核对最终控制器。setsid 可能派生进程，启动 PID 不能证明脱离终端成功。

```bash
cat "$OPS/status.json" "$OPS/heartbeat"
PID=$(awk '/^  "pid":/ {gsub(/,/, "", $2); print $2; exit}' "$OPS/status.json")
ps -p "$PID" -o pid,ppid,sid,tty,lstart,etime,nlwp,rss,cmd
awk '{print $22}' "/proc/$PID/stat"
tail -n 30 "$OPS"/launch-*.log
find "$OPS/attempts" -name progress.json -printf '%T@ %p\n' | sort -nr | head
find "$AUDIT/fit" -name '*_progress.json' -printf '%T@ %p\n' | sort -nr | head
sleep 25
cat "$OPS/heartbeat" "$OPS/status.json"
```

对照 status 的 session、pid、start_ticks、命令行和 /proc 第 22 字段。确认独立 SID、TTY 为 ?、
PPID 已脱离原交互终端，心跳推进，并看到 active 对应请求的日块、epoch 或收据推进。
等待资源时先查 wait 和 nvidia-smi，待真正推进再确认。大文件完整性核验可能跨过多个轮询周期。
worker.log、registered.json、request.json、receipt.json 位于 OPS/attempts/阶段/对象/签名/代次。
每轮时间、预算内剩余 ETA、峰值 RSS 和显存见 *_progress.json 和最终历史，排队和审计另计。

## STOP、恢复和单阶段

```bash
afr_v4_mount_ready && touch "$OPS/STOP"
```

STOP 停止新派发，拟合在当前 epoch 完成并写好恢复点后退出，评分按日或汇总边界退出，
已启动的报告排空。等状态为 stopped 且控制器退出后再恢复。控制器意外退出时保留 active.json，
新控制器会按 PID、start_ticks、命令、请求签名和 generation 等待存活 worker，再读取其收据。
启动时批次 flock 防止重复控制器。不要手工删除锁或重命名历史产物。

```bash
if afr_v4_mount_ready; then
  if [ -f "$OPS/STOP" ]; then mv "$OPS/STOP" "$OPS/STOP.$(date -u +%s%N)"; fi
  launch_afr_v4_gpu4 --stage all --resume --commit-results
fi
```

需要分阶段补全时，每次只选一条并等待结束。单阶段核验现有前置收据，缺失项记为阻塞；
从空目录启动可用 source。fit 到全局选择锁，evaluate 到主包，threshold 在主包后补附录和综合包，
report 只汇总已存在的计算产物。退出 0 表示所选流程完成，2 表示缺口或提交受阻，3 表示停止。
环境、锁、挂载或不可交付的全局错误另行非零退出。

```bash
launch_afr_v4_gpu4 --resume --stage source
launch_afr_v4_gpu4 --resume --stage fit
launch_afr_v4_gpu4 --resume --stage evaluate
launch_afr_v4_gpu4 --resume --stage threshold
launch_afr_v4_gpu4 --resume --stage report --commit-results
```

```bash
cat "$OPS/status_main.json" "$OPS/status_combined.json" "$OPS/commit_status.json"
find "$G" -name QC.json -print -exec cat {} \;
```

按当前 status.json 的 packages 确认代次。未运行的阶段可能没有状态文件，旧文件可能属于更早的尝试。

## 训练矩阵与防泄漏

|监督|频率，均为 p5_p15|每对象训练|只读对照|
|---|---|---|---|
|C，FFN competition|30min、1h、2h、day|FULL_I_CE、FULL_I_GAP_CE|同频 B、TimeE 和 v3|
|E，head competition|30min、1h、2h、day|FULL_I_CE、FULL_I_GAP_CE|同频 D、TimeE 和 v3|

design.plan 固定 16 条。原专家是按验证 inflow MAE 选择的 best_checkpoint.pt。
历史来源锁定 4a51969 的 v3 综合包 cc17d47e17494db88a9c3276e75e801b。
保留 v2 partial。C_1h 只读 56 个 v2 和 9 个 v3 日块，不重算补缺。
先用原字段重算请求签名和日块 seal，再由已核验的 NFS 导出根及挂载相对路径解析 canonical root。
GPU4 本地输入单独映射。路径越界、文件大小、SHA256、schema、标签、节点顺序、日历、采样、
schedule seed、物理版本、scaler 或样本身份不一致均阻塞对应对象。CPU2 的历史 stamp 保留，
本机 stamp 另存并在使用中复查。历史对照以 Git 固定的 v3 全量及逐日逐采样表为准，
按对象、split、scope、日期、采样和样本量配对。I_CE、I_GAP_CE 和 P_CE 取各自 MAE 快照。

训练只读 42 的 20 日，验证 42–46 各 4 日，各 7,789,240 行。全局选择锁落盘后才展开测试
42–46 各 5 日、9,736,550 行。每块按目标 slot 11–287 再按原节点序，277×1406。
读取 all_sp_c.npz 已标准化 x，复用 windows 核对 x_raw、y、末步观测和 fixed bit。
旧缓存三列仅用于核对及分组。首训练窗口在本分类器初值上核对整网数学路径和逐道路 gather。

输入为四个独立 1→8→8 SiLU MLP，速度/计数经 2→32→32 和 2×sigmoid 调制 Value32。
NID16、逐步 TOD8、JointHour8 与 Value 合并后做一次 0.1 dropout。
JointHour 用官方 arranged_rest×24+TOD//12。再拼相对位置×道路 Adaptive32。
按时间、通道顺序展开 12×96，接 1152→16→SiLU→2，头无 dropout。
静态参数分解为 4×88、1152、22496、2304、384、539904 和 18482，共 585074。
运行时逐组记录模型实际参数和初始化 SHA，核对 Adam 覆盖、梯度与位移。初始恒等门的前层
首步梯度可以为零。表访问数按每轮完整排列推导。门统计使用固定等距 4096 个训练行的所有步和通道，
近零和近二分别为小于 .02、大于 1.98。仅在验证或测试统计分组时使用末步观测的训练四分位边界。

每条轨迹以 seed 42 在 CPU 新建，独立重置 Adam、dropout 和 PCG64。按日和日内打乱，
跨日携带尾批，实际道路行批量 16384。学习率 .001，weight decay .0001，FP32，无 AMP、TF32 和 compile。
物理 final 流入绝对误差先提升到 FP64，delta=e1−e0，正选 0、负选 1、完全平局用 fixed bit。
两条分别对流入赢家使用普通 CE 和乘 FP32(abs(delta)/完整 train42 平均 gap) 后的 CE，按实际批行数求均值。
零代价信号或单类按轨迹标记，不计入完整训练。
10–50 轮，验证流入 MAE 与 production BA 累计严格改善超过 .00001、.0001 才重置各自耐心。
所有可定义监控都耗尽 8 次耐心才早停。两个快照各自严格择优并列留早，主方法只比验证 MAE，
同值优先 FULL_I_CE。预算用尽单列 budget_limit。

## 评分与交付

硬路由按 logits argmax，平局选 0，同一专家承担整行 raw 和 final。逐行核对
MAE 等于 Oracle MAE 加平均错分 gap。classifier_metrics 为全侧，metrics_by_day_seed 的
daily、date、seed 分别为日×采样、日期、采样。seed_summary 给五采样均值及样本标准差。
WAPE 为百分数，objective 为四状态 final MAE 加 .5×raw MAE。inflow 为主标签，
production 按原任务 near 平局给 bit，exact 仅精确任务平局给 bit。near 为差值不超过
1e−6×(1+两项绝对值最大值)。confusion_matrices 为真类行、预测列，另给排除平局和 near 的诊断。
无支持或分母为零留空。vs_* 为当前减对照，Base 为 TimeE，random 为 B/D，训练侧缺历史 Base 和 B/D。
high_gain 和 low_gain 以全量为分母，高 gap 严格大于 v3 验证 q75，分箱右闭。
gain_over_same_mix 为按本方法专家比例加权的 force0/1 MAE 减实际 MAE，
描述相同分流比例下按样本选择带来的净变化，无额外训练或随机抽样。
兑现率和达到 TimeE 所需比例都以固定专家减流入 Oracle 为分母。score_gap_bins 分侧描述分数十分位。
阈值附录只用两种新方法的 MAE 快照。按验证 p1 同分整体扫描，含默认 .5 和两个常数策略，
并列优先 .5、再取最近、再取较小值。FP64 舍入到 .5 且 logit 差为正时使用 .5 向上的相邻值。
先锁验证 MAE 和流入 BA 阈值，再一次性应用测试。默认路由及混淆矩阵须复现，不改主选择。

所有阶段共用一个队列。拟合和评分最多 4 个 GPU worker，每卡一项。来源和阈值阶段最多 8 个 CPU worker。
批次最多 128 个逻辑核，并受 affinity 和 cgroup 限制。留出一个核后按并发上限均分不重叠的核，
128 核时每个 GPU worker 31 核、CPU worker 15 核，interop 1。
每 20 秒轮询，空闲显存至少 12000 MiB，
无计算 PID，取得原 UUID 锁后复查。子进程继承 FD，注册完成再启动，只看该 UUID 的 cuda:0。
批次 RAM 上限 768 GiB、启动可用量一半及扣除 max(64 GiB,20%有效总量) 后余量取小，
控制器预留 2 GiB，单 GPU worker 最多 160 GiB、CPU 最多 80 GiB。按资源准入和峰值 RSS 核验，
无内核硬隔离。拟合和评分按清单顺序最多并行读取 3 个日块，按对象驻留训练及验证输入，
两种损失复用。只在 minibatch 生成表征。
无空卡等待不计失败，每次启动单对象每阶段最多 3 次尝试，失败和损坏证据原位保留。

原件在 CPU2 的 AUDIT/阶段/对象/签名/代次，完整恢复点在 fit/对象/签名/epochs/方法/代次。
每轮原子保存全模型、Adam、CPU/CUDA RNG、shuffle 状态、顺序摘要、历史、最佳快照和耐心。
恢复从最新有效同签名轮次开始。源码和输入身份分阶段绑定，评分变化保留拟合，阈值变化保留主包，
报告变化保留计算。挂载消失或变更时停止，恢复原挂载后使用同一批次。分类完成以独立收据和文件
完整性为准。原件已在 CPU2 正式存储，核验即可。GPU4 本地仅保留既有调度锁。

主包和综合包分别交付到 G/代次。partial 包保留有效结果、全矩阵状态和缺口，QC.passed 为 false。
完整原件保留在 CPU2，按代次核验和检索。
按 artifact_manifest.json 的 parts 顺序在 Git 外二进制串接，核对原始 bytes 和 SHA256。
交付时自动逐片及重组核验。--commit-results 仅按交付清单暂存并独立本地提交，
不混入其他路径。分支改变、其他暂存项、Git 身份或权限问题记为 commit_blocked，
保留已交付目录与索引，排除原因后通过 report --resume --commit-results 重试。
同代已提交时只记录已有 SHA。
