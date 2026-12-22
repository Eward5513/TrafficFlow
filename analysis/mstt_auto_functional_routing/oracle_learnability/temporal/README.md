# GPU4 AFR v5 完整时序路由与两阶段独立 TSF

> 常规交付只在现有报告路径写 Markdown，并更新本工作树的实验索引。原件、清单和 QC 在 CPU2 逐文件核验。原有本地提交选项只覆盖本批报告和索引，不推送。另行明确授权的单批审计数据例外见根目录 AGENTS.md。

协议 `afr_temporal_flatten_two_stage_v5`，固定批次 `timee_afr_v5_temporal_flatten_two_stage_gpu4`。
本目录只定义执行流程。下列命令供代码审查通过、用户另行授权正式执行后使用。

## GPU4 宿主机操作

在分支 `exp/mstt-functional-routing` 的实际工作树根目录启动交互 Bash。
沿用本机 .bashrc 的 trafficflow 环境和三个数据根，每次新开终端先设置会话。
沙箱内的 CPU2 可能只读，应在宿主机核对。入口会用既有 check_mount 核验 NFS 来源、类型、
挂载点、设备与可写权限。运行日志和磁盘临时目录都留在 CPU2，训练工作数组使用 GPU4 共享内存。不要更改共享锁目录。

```bash
source "$HOME/.bashrc"
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
cd "$TRAFFICFLOW_CODE_ROOT"
unset CUDA_VISIBLE_DEVICES MSTT_AFR_DIRECT
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
AFR5=("$CONDA_PREFIX/bin/python" -B -u -m analysis.mstt_auto_functional_routing.oracle_learnability.temporal)
B=timee_afr_v5_temporal_flatten_two_stage_gpu4
R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
OPS="$R/operations/mstt_auto_functional_routing/$B"
AUDIT="$R/audits/mstt_auto_functional_routing/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/gpu4/$B"
git status --short --branch
git log -1 --oneline
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
printf '%s\n' "$CONDA_PREFIX" "$TRAFFICFLOW_DATA_ROOT" "$OPS" "$AUDIT" "$G"
findmnt -T "$TRAFFICFLOW_OUTPUT_ROOT" -o TARGET,SOURCE,FSTYPE,VFS-OPTIONS
findmnt -T /dev/shm -o TARGET,FSTYPE,VFS-OPTIONS
df -h /dev/shm "$TRAFFICFLOW_OUTPUT_ROOT" "$TRAFFICFLOW_TMP_ROOT" .
grep -E 'MemAvailable|Shmem:' /proc/meminfo
grep Cpus_allowed_list /proc/self/status
ls -ld "$TRAFFICFLOW_TMP_ROOT/trafficflow/control/gpu_uuid_locks"
```

首次完整启动。仅在用户授权本地提交实际结果时保留 `--commit-results`。
`--detach` 新建独立会话，关闭标准输入，将输出和错误写入唯一 launch 日志。省略该选项可在前台运行。

```bash
"${AFR5[@]}" --detach --stage all --commit-results
```

监控时核对控制器 PID、start_ticks、SID、心跳推进、当前 session 和阶段收据。
启动命令返回只表明进程已创建。检查空卡等待、共享内存分配、各进程 RSS、已验收阶段卡时和每个尝试的日志。

```bash
cat "$OPS/status.json" "$OPS/heartbeat"
df -h /dev/shm "$TRAFFICFLOW_OUTPUT_ROOT"
PID=$(awk '/^  "pid":/ {gsub(/,/, "", $2); print $2; exit}' "$OPS/status.json")
ps -p "$PID" -o pid,ppid,sid,tty,lstart,etime,nlwp,rss,cmd
awk '{print $22}' "/proc/$PID/stat"
ls -lt "$OPS"/launch-*.log
find "$OPS/attempts" -name progress.json -printf '%T@ %p\n' | sort -nr | head
find "$OPS/attempts" -name worker.log -printf '%T@ %p\n' | sort -nr | head
cat "$OPS/status_combined.json" "$OPS/commit_status.json"
find "$G" -name QC.json -print -exec cat {} \;
```

停止派发。已启动的任务到 epoch、日块或汇总边界退出。等控制器退出后再恢复。

```bash
"${AFR5[@]}" --stop
```

沿用现有批次、签名、已验收产物及普通 epoch checkpoint 时，取得控制器锁后保存旧 STOP。

```bash
"${AFR5[@]}" --detach --stage all --resume --commit-results
```

单阶段命令每次选一行，等待结束再继续。前置收据缺失只记缺口。首次单跑 source 可去掉 --resume。
fit 含全部轻量、T-MAE、指定对象的 T-CE 和选择锁。test 合并测试提取、固定快照评分及干预。
score 完成训练与验证侧评分及干预，复用 test 收据。推荐一次运行 all，跨进程单跑 fit 或 score
若要使用已释放的训练表征，会按对象重新提取并严格比对原特征和物理数组 SHA。
audit 为分侧 CPU 审计，threshold 为验证锁定的独立附录。report 可重试汇总、交付及结果提交。

```bash
"${AFR5[@]}" --detach --resume --stage source
"${AFR5[@]}" --detach --resume --stage cache
"${AFR5[@]}" --detach --resume --stage fit
"${AFR5[@]}" --detach --resume --stage test
"${AFR5[@]}" --detach --resume --stage score
"${AFR5[@]}" --detach --resume --stage audit
"${AFR5[@]}" --detach --resume --stage threshold
"${AFR5[@]}" --detach --resume --stage report --commit-results
```

控制器退出码 0 表示所请求阶段通过，2 表示 partial 或提交受阻，3 表示停止。环境、挂载、锁或全局身份错误另行非零退出。
若挂载失效，先恢复原挂载再 resume。保留失败目录，不手工删除锁、不改收据。

## 矩阵与配对

`design.py` 固定 50 条。C 为 ffn_competition，E 为 head_competition。各用 30min、1h、2h、day
的 variable_<frequency>_p5_p15，AllSpC2All，重建末步，1406 道路，6 输入和 4 状态。
第一阶段只读使用原五采样验证流入 MAE 最低的 best_checkpoint.pt。严格加载并核对 100 轮历史、配置、
训练输入、图、物理版本 independent_fcd_v1、节点顺序、标准化、日历及候选。
固定 v3 提交 4a51969 的 cc17d47e17494db88a9c3276e75e801b 与 v4 提交 ede423b 的
f364d9cf43bb4014a7f12a3172113517。C_1h 保留 56 个 v2 块和 9 个 v3 补缺块。v2 仍为 partial。

|方法|输入|隐藏宽度|头参数|目标|条数|
|---|---|---:|---:|---|---:|
|M16|Mean96|16|1586|production CE|8|
|M64|Mean96|64|6338|production CE|8|
|F16|Flatten1152|16|18482|production CE|8|
|F64|Flatten1152|64|73922|production CE|8|
|F64-MAE|Flatten1152|64|73922|ST MAE|8|
|T-MAE|可训练独立 TSF + Flatten|64|73922|ST MAE|8|
|T-CE|同 T-MAE，限 C_30min 与 C_day|64|73922|production CE|2|

- 输入标记为实际 TOD 和官方 arranged_rest × 24 + hour。C 从原 embedding、含门控的 Value32、NID、
  时间表、Adaptive32 和带 RoPE 的时间注意力、全路网空间注意力及残差到 blocks.0.ffn_norm。
  E 再经共享 FFN176、dropout 和残差到 head.norm。独立复制对应模块与 buffers，按名、形状、storage、
  SHA256 和首批 eval 结果核对。C 不包含 FFN，E 不包含专家预测头。训练时整支可学习。预测器单独持有，
  始终 eval、关闭参数梯度，逐轮核对 SHA 和 grad。缓存和推理阶段关闭反向。
- 原 router 的 pre-hook 与上述位置配对。Mean 为 inputs.mean(1)，Flatten 为
  inputs.transpose(1,2).flatten(2)，验证还原 [B,12,1406,96]。单层隐藏 MLP 为 Linear、SiLU、Linear。
  新头独立 CPU seed 42，核对 F64、F64-MAE、T-MAE、T-CE 初值相同。每道路窗口仅生成两个 logits，
  同一选择用于全部四状态的 raw 与 final。只输入合法表征。部署 argmax，并列选 0。
- production CE 直接拟合原任务赢家。原 scaler 将 raw、final 分别转成车辆数一次，零值参与平均。
  对专家 j，L_j = mean4 |final_j − y| + 0.5 × mean4 |raw_j − y|。
  两损失差不超过 1e−6 × (1 + max(|L0|, |L1|)) 时用生产 fixed bit。exact 仅精确任务平局用 bit。
  inflow 单独用 FP64 final 流入误差，精确平局用 bit，near 由流入误差套用同一公式。
- ST 取 p = softmax(logits)，r = one_hot(argmax(logits))，权重 r + (p − detach(p))。
  先选择冻结投影后的物理候选，再算所选 final 四状态 MAE + 0.5 × 所选 raw 四状态 MAE。
  运行时对照 choose 与道路选择后投影。反向通过概率代理回到新头及可训练支路。离散选择没有真实的 ST 梯度。
- 训练 sampling seed 42 的 20 日，验证 42–46 各 4 日，测试 42–46 各 5 日。
  日期按正式 manifest，目标 slot 11–287，再按原道路顺序。支持数 7789240、7789240、9736550。
  schedule seed、模型 seed 和 shuffle seed 分别记录。按 [42, epoch] 初始化 PCG64。轻量按日与块内行打乱，
  跨日尾批拼接。TSF 按完整窗口打乱，训练及评分都保留全部道路。两组分别核对共同轮次的顺序摘要和学习率。
- 轻量为 Adam，lr .001，weight decay .0001，batch 16384，10–50 轮。验证流入 MAE 累计严格改善超过
  .00001 重置耐心，连续 8 次未达即早停。独立 TSF 复用 TimeE 的 AdamW 参数分组、矩阵衰减 .0001、
  训练/评估 batch 16/32、100 轮、5 轮 warmup、LibCity cosine、初始及最低 .000001、基准 .001、
  clip 5、原 dropout .1。均 FP32，禁用 TF32/AMP。每轮五采样验证流入 MAE 等权平均，最小值严格择优并列留早。
  测试不参与选择。首轮和末轮均可入选。

## 对象流水线和存储

**50 条训练全部必跑**，包括 C_30min 和 C_day 的 T-CE。48 GPU-hours、轻量等阶段合计
8 GPU-hours 和单条独立 TSF 约 4 GPU-hours 仅为历史规模估算。实际耗时可超过估算，
不参与派发、停止、轮次、选模或 QC。保留手动 STOP、训练自身的早停规则以及真实错误记录。
正常完成要求 50 条训练、16 份提取清单、24 份三侧评分和对应审计、8 份阈值附录及全部 QC 通过。

1. CPU source 复用 v4 校验器固定原 v2/v3 请求、路径和数据签名，再与 v4 逐块比对。
   此时测试只查历史身份元数据。CPU prepare 在领卡前按日加载训练与验证窗口、日历和历史参考，
   核对 SHA、标准化、原始标签、fixed bit 与行顺序，组装到控制器持有的匿名 tmpfs 文件。
   source 校验与 prepare 组装分别读取历史块。保留这两步可原样使用 v4 校验器。
2. GPU cache 按日直接写共享 FP32 Flatten，核对序列还原、router 和冻结身份，执行 v3 的
   margin、翻转率、绝对代价与同路由指标分解。逐值容差 .0005 + .00002 × |历史值|。
   回放中的 gpu 指 v3 参考，cpu 指本次回放。每块通过后，其历史参考区复用为 Mean96、
   冻结物理候选和监督。各方法用同一文件描述符的写时复制视图读取数据，不做全量复制。
3. 各对象独立派发 light、T-MAE 和适用的 T-CE。五种轻量方法依次独立初始化和训练。
   两种独立 TSF 只取首批 16 个完整窗口对应的 Flatten 做前缀核对，逐轮使用驻留的标准化窗口、
   日历和冻结候选。验证选模后核对共同初始化与打乱顺序，全部方法锁定才能提取该对象的测试表征。
4. 训练和验证各自按日复用共享数组评分。测试最多预取下一天的窗口和历史块，同日提取、
   回放、全部 MLP 评分、三个 F 方法的 12 片干预共用一份 Flatten，独立 TSF 用当天原始窗口。
   同日决策与候选配对后归档，测试表征在该块计算与摘要完成后释放。训练和验证共享区留到该对象
   所有已请求阶段结束，完整运行包括分侧 CPU audit 和验证锁定的 threshold。最后关闭匿名文件，
   机器与进程退出后无命名缓存需要清理。会话 resident.json 记录分配、实际占用和释放，
   正式报告保留原分配记录及本次会话记录。重查审计、阈值与报告只依赖永久证据。
5. OPS 下每次尝试独立保存 request、registered、progress、worker.log 和 receipt。
   原件直接写 CPU2 的 AUDIT/阶段/对象或对象.split/签名/代次，保留 days、epochs、barriers。
   每轮保留模型、优化器、调度、RNG、耐心和历史，保留 best_checkpoint.pt、末轮 resume.pt、
   每方法 completed 内的配置、来源、历史和选择。保留 physical.npz、逐行 decisions.npz、
   回放 QC、原始审计表及清单。测试侧决策随测试日块写入原 score/对象.test 目录，共用 test 的签名及代次。每块保留原身份、输入序列与
   Flatten SHA、shape/dtype、物理字段 SHA、提取位置、checkpoint 和代码来源。
   清单明确 flat_archived=false，完整隐藏序列和 Flatten 不写 CPU2、本地 /data 或 Git。
   每个写入 worker 最多挂起一个日块，先在 RAM 序列化及计算 SHA，原子写入并同步，
   下一个块提交前等待上一个写完。审计读取同一份字节核对 SHA 并解码，最终核验文件身份。
   无第二份归档。失败保留原件并记入缺项，不自动循环重试。

## GPU4 资源准入和监控

- 全部阶段合计最多 4 个 GPU worker。每个独占一张经共享 UUID 锁、无计算 PID、空闲至少
  12000 MiB 和锁内复查的卡。CUDA_VISIBLE_DEVICES 只暴露该 UUID，空卡不足等待。
  同时最多两个大块 I/O 阶段，其余可穿插训练。独立 CPU worker 至多 8 个。
  按实时 affinity 和 cgroup 分配不重叠核，留一核且合计不超过 120。128 核时纯 GPU 每项
  至多 30，纯 CPU 至多 15，混合新派发 15/7，限制 OMP/MKL/Torch，interop 1。
- 初始 RAM 额度取 768 GiB、可用一半和扣留 max(64 GiB,20% 有效总量) 后余量的最小值。
  每次派发再查主机和 cgroup 实时余量，内存恢复时可按同一公式调高额度，控制器留 2 GiB，每 worker 计 32 GiB 私有空间。
  每对象按 40 日各字段 shape 和 dtype 分配约 78.7 GiB，跨 worker 只计一次，最多 4 个驻留对象。
  验证 /dev/shm 为可写 tmpfs，另留 2 GiB，再实际预分配。空间暂不足等待，挂载不符合要求
  或单对象超过容量则明确报错，无本地磁盘回退。status.json 给出活动进程、等待原因、
  共享分配字节及剩余 tmpfs。多个进程的 RSS 包含相同映射，不宜直接相加。没有设置内核硬隔离。
- 实施时宿主机可见 8 张 24564 MiB RTX 4090、128 逻辑核、约 1.4 TiB 可用 RAM，
  /dev/shm 约 747 GiB 可用，本地 /data 余约 81 GiB，CPU2 约 45 TiB。
  到 CPU2 的 eno1 协商速率 1 Gbit/s。未做吞吐和峰值实测。全流程启动检查 CPU2 至少
  320 GiB 空闲、工作树至少 4 GiB。按日约 1.79 GB、八对象三侧约 0.93 TB 的 Flatten
  只作临时工作数据。gpu_hours.json 和 CSV 汇总已验收 GPU worker 的实际运行秒数，
  含复用收据，不含排队和失败尝试。失败详情查对应 OPS 日志。

## 阅读结果

- classifier_metrics、metrics_by_day_seed、seed_summary、macro_metrics 给三侧总体、日采样、日期、采样、
  采样均值和样本标准差、频率及 C/E 等权对象汇总。WAPE 为百分数。固定专家与固定融合在完整验证上选择，
  融合取专家 1 权重 0–1 步长 .05，共用四状态。posthoc_fixed 仅作诊断。paired_comparisons 为左减右，
  TimeE 与随机 B/D 仅有历史验证和测试。P_CE 与 FULL_I_CE 只读引用验证 MAE 快照。
- confusion_matrices 按 production、exact、inflow 分 all、non_exact、non_near，真类行、预测列。
  gap_cost_bins 复用 v3 验证流入四分位右闭分箱，高代价严格大于 q75。
  task_gap_cost_bins 另用本轮验证的精确任务损失差四分位，task_recovery 以验证流入所选固定专家的任务损失为基准。
  硬选择按各自精确赢家核验
  误差 = Oracle + 错分 gap 均值。task_selected 用原 FP32 任务损失，物理汇总用 FP64。
  兑现率为 (固定−当前)/(固定−流入 Oracle)，空间不超过 1e−10 留空。gain_over_same_mix 为同占比随机期望减实际。
  conditional 按道路、时段、官方日型、末步流入、速度和计数统计。缺类 BA、无分母比率留空。
- classifier_history、parameter_learning、snapshot_selection 给轮次、梯度、位移、成本与选择。
  temporal_weights 将 Flatten 首层恢复为 [hidden,12,96]，占比使用各片 Frobenius 范数之和作分母。
  temporal_intervention 的 slot 0–11 从最早到最近，各次仅将该片替换为同道路的 12 步均值。
  阈值附录沿用 v4，在各方法的验证 p1 上整组移动同分值，扫描流入 MAE 和 BA，默认规则保持 argmax。
  验证锁只应用测试一次。MAE 输出分数不保证校准。
- 交付目录 G/<generation> 包括 REPORT.md、QC.json、BLOCKERS.md、清单、明细表和资源统计。
完整原件保留在 CPU2，按代次核验和检索。
  在 Git 外二进制拼接，逐片和重组均核对字节数与 SHA256。原件留在 CPU2。
  --commit-results 仅暂存交付清单内文件并独立本地提交，不 push。无关暂存项、身份或权限问题会记录
  commit_blocked。保留现场，排除原因后使用 report 恢复命令。
