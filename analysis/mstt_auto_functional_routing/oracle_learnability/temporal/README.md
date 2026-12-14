# GPU4 AFR v5 完整时序路由与两阶段独立 TSF

协议 `afr_temporal_flatten_two_stage_v5`，固定批次 `timee_afr_v5_temporal_flatten_two_stage_gpu4`。
本目录只定义执行流程。下列命令供代码审查通过、用户另行授权正式执行后使用。

## GPU4 宿主机操作

在分支 `exp/mstt-functional-routing` 的实际工作树根目录启动交互 Bash。
沿用本机 .bashrc 的 trafficflow 环境和三个数据根，每次新开终端先设置会话。
沙箱内的 CPU2 可能只读，应在宿主机核对。入口会用既有 check_mount 核验 NFS 来源、类型、
挂载点、设备与可写权限。临时文件和运行日志都留在 CPU2。不要更改共享锁目录。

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
df -h "$TRAFFICFLOW_OUTPUT_ROOT" "$TRAFFICFLOW_TMP_ROOT" .
ls -ld "$TRAFFICFLOW_TMP_ROOT/trafficflow/control/gpu_uuid_locks"
```

首次完整启动。仅在用户授权本地提交实际结果时保留 `--commit-results`。
`--detach` 新建独立会话，关闭标准输入，将输出和错误写入唯一 launch 日志。省略该选项可在前台运行。

```bash
"${AFR5[@]}" --detach --stage all --commit-results
```

监控时核对控制器 PID、start_ticks、SID、心跳推进、当前 session 和阶段收据。
启动命令返回只表明进程已创建。检查空卡等待、预算预留和每个尝试的日志。

```bash
cat "$OPS/status.json" "$OPS/heartbeat" "$OPS/gpu_hours.json"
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

恢复沿用原批次、签名、预算和历史，取得控制器锁后保存旧 STOP。异常退出后也用此命令。

```bash
"${AFR5[@]}" --detach --stage all --resume --commit-results
```

单阶段命令每次选一行，等待结束再继续。前置收据缺失只记缺口。首次单跑 source 可去掉 --resume。
fit 含轻量、主 TSF、补充 TSF 和选择锁。test 只做测试缓存。score 为三侧固定快照评分及干预。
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
若挂载失效，先恢复原挂载再 resume。保留失败目录，不手工删除锁、不改收据或账本。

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

## DAG、存储和预算

1. CPU source 使用 v4 校验器固定原始 v2/v3 请求、路径和数据签名，再与 v4 逐块核对。
   此时测试只查历史身份元数据。GPU cache 提取训练与验证，按对象、split、seed、日期保存 FP32 序列和候选，
   同时产出回放 QC。逐值容差 .0005 + .00002 × |历史值|，执行 v3 的 margin、翻转率、绝对代价与同路由指标分解。
   复用代码中的 gpu 指 v3 参考，cpu 指本次回放。原始输入、fixed、标签定义和序列还原均单独核对。
2. 已就绪对象先派 T-MAE。五个轻量任务顺序复用同一进程的训练/验证数组，逐方法独立重置并归档。
   TSF 重新核对原始标准化窗口与缓存 SHA，使用冻结候选，逐批执行独立编码器。全部主任务完成或明确受阻后准入 T-CE。
   各对象的 barriers 记录所有有效方法和缺口。只有存在锁的对象才能提取 test，只有锁中模型能评分。
3. 按对象、split 拆分 GPU score 和 CPU audit，允许与其它对象训练并行。
   测试缓存未就绪时可先评分训练与验证。CPU threshold 汇合验证和测试收据，先锁验证规则后读取测试决策。
   最后 CPU report 汇总实际覆盖、归档核验、QC、交付和可选本地提交。
4. 整批最多 4 个 GPU worker，每个独占一张通过共享 UUID 锁、无计算 PID、空闲至少 12000 MiB 和锁内复查的卡。
   CUDA_VISIBLE_DEVICES 仅暴露一个 UUID。空卡不足等待。CPU worker 至多 8 个。共享 affinity/cgroup 上限，
   留一核且算子合计不超过 120。128 核时纯 GPU 每项至多 30，纯 CPU 至多 15，混合新派发 15/7，
   实际只用剩余不重叠核。限制 OMP/MKL/Torch，interop 1。RAM 取 768 GiB、可用一半和扣留
   max(64 GiB,20% 有效总量) 后余量的最小值。控制器预留 2 GiB，轻量 104 GiB，其余各 32 GiB。
   检查 RSS 峰值，未设置内核硬隔离。
5. 实施时宿主机可见 8 张 24564 MiB RTX 4090、128 逻辑核、约 1.4 TiB 可用 RAM，
   本地 /data 剩约 81 GiB，CPU2 约 45 TiB。到 CPU2 的 eno1 协商速率 1 Gbit/s，未做吞吐压测。
   完整序列每对象约 116.7 GB，共约 0.93 TB，另需候选、日志和权重。一次只派一个 cache/test 写入任务，
   以及一个 light/score 批量读取任务。顺序读取，每个写入任务最多异步保留一个待完成日块，同日干预复用显存。
   实测日块耗时和有效吞吐写入清单。全流程启动要求 CPU2 空闲 1400 GiB，另查工作树空间。
6. 总预算 48 卡时，缓存、轻量及 GPU 评分共预计 8，8 条主 TSF 预计 32，2 条补充预计 8。
   每条 TSF 估算 4 卡时。账本按单调时间累计所有 GPU 尝试，含失败和重试，CPU-only 不计。
   GPU 派发先预占再启动，TSF 每次最多预占 5 小时，其余最多 1 小时，完成即结算释放余量。
   为未决 test 各留 600 秒、score 各留 200 秒。达到预占边界从日块或 epoch 续接，同一轨迹不缩短轮数。
   异常卡死有进程级超时兜底，回退最近有效恢复点。控制器丢失后先按 PID、start_ticks、命令和请求接管等待，
   无法恢复实际结束时间时按整段预占保守计费并标记。预算不足标记 budget_blocked，继续可执行 CPU 审计，
   生成 partial。resume 不增加总预算。额外卡时须另行授权。
7. OPS 下每次尝试独立保存 request、registered、progress、worker.log 和 receipt。每次启动每节点至多三次失败尝试。
   原件直接落在 CPU2 的 AUDIT/阶段/对象或对象.split/签名/代次。days 和 epochs 下保留有 SHA 的日块及每轮模型、
   优化器、调度、RNG、最佳引用、耐心和历史。每方法 completed 内含配置、来源、历史和选择。
   大缓存留在 CPU2，按签名复用，不自动清除，不复制第二份、不进 Git。失败证据原位保留。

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
- 交付目录 G/<generation> 包括 REPORT.md、QC.json、BLOCKERS.md、清单、明细表和资源账本。
  实际缺项保留，QC.passed 为 false。超过 89,999,999 字节的文件按 artifact_manifest.json 中 parts 顺序
  在 Git 外二进制拼接，逐片和重组均核对字节数与 SHA256。原件留在 CPU2。
  --commit-results 仅暂存交付清单内文件并独立本地提交，不 push。无关暂存项、身份或权限问题会记录
  commit_blocked。保留现场，排除原因后使用 report 恢复命令。
