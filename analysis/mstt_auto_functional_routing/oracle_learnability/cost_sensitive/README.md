# CPU2 冻结专家代价敏感硬路由

独立协议 `afr_cost_sensitive_v3`。本目录只有实现和运行说明。以下命令供审查后获准执行时使用。旧 v2 主 QC 仍是 partial，本协议不派发 LODO、线性模型、树或 MSTT 训练。

## 运行环境

在 CPU2 交互式 Bash 中运行。该机 bashrc 的默认代码根是另一工作树。先进入本分支工作树并重设当前进程的代码根。共享程序只通过 data_root.py 和 protocol.paths 取得四个根。

```bash
source "$HOME/.bashrc"
cd /mnt/gpu2Data/tzhang174/TrafficFlow-worktrees/mstt-functional-routing
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
unset MSTT_AFR_DIRECT
PY=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
B=timee_afr_v3_cost_sensitive_router_cpu2
O="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_auto_functional_routing/$B"
T="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$B"
G="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_auto_functional_routing/report/cpu2/$B"
CS=("$PY" -B -u -m analysis.mstt_auto_functional_routing.oracle_learnability.cost_sensitive
    --workers 8 --threads 15 --cpu-limit 120 --memory-gib 384 --worker-gib 48)
git status --short --branch
printf '%s\n' "$PY" "$TRAFFICFLOW_CODE_ROOT" "$TRAFFICFLOW_DATA_ROOT" "$O" "$T" "$G"
```

现场预期数据和输出根均为 `/data/tzhang174/TrafficFlow`，临时根为 `/data/tzhang174/trafficflow-local/tmp`。核对分支 `exp/mstt-functional-routing`。首次运行前检查批次冲突，已有状态先查下节。启动器本身取得非阻塞 flock，所有 worker 继承该文件描述符。

```bash
launch_cost_router() {
  local log
  mkdir -p "$T" || return 1
  log="$T/launch-$(date -u +%Y%m%dT%H%M%S%NZ).log"
  nohup setsid "${CS[@]}" "$@" </dev/null >>"$log" 2>&1 &
  printf 'launcher=%s log=%s\n' "$!" "$log"
}
if [ ! -e "$O" ]; then
  launch_cost_router --stage all
else
  printf 'Existing batch %s\n' "$O"
  cat "$O/status.json"
fi
```

### 阶段与恢复

以下为互斥操作示例，每次只选一条。单阶段可以从空目录用 --resume 启动。先确保控制器和子进程退出，已有 STOP 先按下节保存。

```bash
launch_cost_router --stage repair_c1h --resume
launch_cost_router --stage main --resume
launch_cost_router --stage fit --resume
launch_cost_router --stage evaluate --resume
launch_cost_router --stage threshold --resume
launch_cost_router --stage report --resume
launch_cost_router --stage all --resume
```

- all 先尝试 C_1h。仅 all 和 repair_c1h 可以调用 CPU 冻结前向，且只针对 C_1h 缺损块。其余七个模型始终只读。main 和 fit 只接受已有的有效补缺收据。没有补缺时其余对象继续，C_1h 四个槽列 blocked。main 到主报告交付为止，fit 到选择锁为止。
- evaluate 使用已有选择锁，完成硬评分及主报告。threshold 只消费已保存的评估数据，在缺少匹配主包时先汇总主包。report 只核验和汇总已有结果，附录收据缺失时综合包为 partial。all 在主报告落盘和交付之后运行阈值诊断。部分主报告也可交付。主包与带阈值附录的综合包分别用新 UUID，不覆盖之前的目录。
- 0 表示所选阶段完成，2 表示存在阻塞或缺口，3 表示 STOP 排空，环境、协议与锁冲突另行非零退出。先检查 status 的 session、reason、blocked、packages 和对应 QC。状态文件可跨尝试保留，PID 消失不能证明成功。若只缺 C_1h，可先单独 repair_c1h，再 all --resume。若仅附录失败，单独 threshold --resume。旧 LODO 的入口仍见上级 README，本批不执行它。
- 程序不自动提交。独立结果包在 `$G/<generation>/`，CPU2 原件在 `$O/reports/<generation>/`。只有获得单独授权后才提交审核包。单文件超过 89,999,999 字节即无损拆分，按 artifact_manifest.json 的 parts 顺序在 Git 外二进制串接，核对原始 bytes 与 SHA256。交付函数会逐片及重组校验。模型、特征、原始决策和训练状态始终留在数据盘。

### 监控与停止

```bash
cat "$O/status.json" "$O/heartbeat"
PID=$(awk '/^  "pid":/ {gsub(/,/, "", $2); print $2; exit}' "$O/status.json")
ps -p "$PID" -o pid,lstart,etime,nlwp,rss,time,cmd
awk '{print $22}' "/proc/$PID/stat"
tail -n 20 "$T"/launch-*.log
find "$O/operations" \( -name first_repair.json -o -name known_flip.json -o -name progress.json -o -name worker.log \) -print
cat "$O/status_main.json" "$O/status_combined.json"
find "$G" -name QC.json -print -exec cat {} \;
```

核对 PID、start_ticks、created，间隔约 20 秒观察 heartbeat 和阶段日志。status 的 active 给出实际线程、affinity、RSS、最近完整 epoch 和当前进度。训练 ETA 按当前方法实测轮时外推至预算上限。STOP 后停止派发，拟合完成当前轮，提取和评分在块或聚合边界退出，汇总排空。

```bash
touch "$O/STOP"
```

确认已排空、锁已释放且没有活跃进程后再恢复。

```bash
if [ -f "$O/STOP" ]; then mv "$O/STOP" "$O/STOP.$(date -u +%s%N)"; fi
launch_cost_router --stage all --resume
```

最多 8 个模型进程，每个 15 个算子线程，同时最多 120 个逻辑 CPU。七模型拟合最多 105。各 worker 独立绑核、限制各线程池，Torch inter-op 为 1，无 DataLoader 子进程。补缺和阈值均逐对象执行，汇总单进程至多 12 线程。CPU affinity、cgroup v2 祖先额度、可用内存和磁盘空间会限制实际派发。总内存按 384 GiB、可用量一半、留下 max(64 GiB, 20%) 后的余量取小，再预留 1 GiB 给控制器。单 worker 默认上限 47.875 GiB，至少需 16 GiB。RSS 是进程采样和峰值核验，非内核隔离。磁盘按设备合并输出 64 GiB、临时 4 GiB、checkout 8 GiB 的预留。每模型只常驻训练和验证特征及监督，评分逐日读候选，按 split 留下分数和掩码。

## 来源与防泄漏

- GPU4 归档 `171b2828ff62a4937af7378e52852ba6f42be7a9`，v2 审阅提交 `7ed4cc16d1d47fd963feb0f7fd47495f01844c04`，实际执行提交 `e73ebd1863ebd1e6335b872a5e34a565f8346215`。唯一 v2 来源为 `report/cpu2/timee_afr_v2_frozen_router_cpu2/partial_review/64278442f7e448e580ed8c8070ddf7f7`。从 Git 固定 export_manifest 和源 manifest，核对历史任务、checkpoint、真实请求签名、源文件状态、节点顺序、原选择锁、日块 seal 与路径。新执行代码指纹另存。C/E 同频比较每块的目标与观测摘要。
- 训练采样 42 的 20 日、验证采样 42–46 各 4 日、测试采样 42–46 各 5 日。每日按目标 slot 11–287、原节点序 1,406 条道路展开，共 389,462 行，包含零值。三侧分别 7,789,240、7,789,240、9,736,550 行。每个模型种子为 42。五个采样共享日期和物理目标。测试已查看，仅作探索性对照。
- 日块在消费时核验完整 SHA、形状、dtype、有限性、目标和观测摘要以及标签公式。七个已完成对象在来源阶段只查元数据与锁，拟合只接收 40 个非测试块。完整测试候选与旧概率在集体选择锁落盘后才由评估读取。C_1h 的独立数据补缺需在拟合前做全量历史复现，不向拟合提供测试块或其回放统计。
- C_1h 以原失败收据、请求和 source.json 为准，严格恢复验证流入最优的原权重，先核对历史训练输入 SHA 与当前哈希。逐日查原封存块，旧索引只读。来源身份冲突阻塞，缓存缺失或损坏才允许在新批次补齐。原记录 56 块可用时最多新增 9 块。使用 batch 4、原 pre-hook 与 CPU FP32。组合清单逐块保留 origin、签名、generation 和 SHA。旧签名及新签名分开校验。每个验证和测试日均与 GPU4 原候选回放。旧块保留原严格 QC。
- 新块逐值门槛为 5e−4 + 2e−5 × |旧值|。沿用生产 near 和 winner 边界。仅接受 GPU logit margin 不超过两个 logit 扰动绝对值之和加 1e−6 的翻转。日翻转率 ≤ 1e−5。按日及 split/seed 对每项 raw、final、整体和 objective 分解 CPU 实际与 GPU 实际之差，等于 CPU 同路由差加 CPU 有符号翻转代价均值。逐行绝对代价之和除以支持数 ≤ 1e−4，扣除有符号代价后仍用 atol=rtol=1e−5。另查 force0/1、fixed bit、inflow Oracle。保留旧判据、逐行代价和道路位置。允许可解释的离散差异，不声称逐比特相同。
- state 下的签名收据指向 operations 内独立尝试。损失代码改变使拟合和下游失效，纯报告代码或本 README 改动只影响报告。失效的自有索引隔离后，逐目标回退最近完整同签名 epoch，核验模型、Adam、随机状态、历史、双监控、最佳引用与 SHA。无可信状态才重做该轨迹。历史证据缺损时保留其他模型，禁止换 checkpoint。

## 训练、判读与字段

固定 AllSpC2All、p5_p15、四频率 C/E，MSTT 冻结。仅输入原始 FP32 mean96，MLP 96→16→SiLU→2 共 1,586 参数。每个目标独立重置相同 seed、模型和 Adam，lr=.001，weight decay=.0001，batch 16,384，日块与块内分别打乱，尾批跨块携带。记录初始化及每轮行序 SHA。每条 10–50 轮，耐心 8。完整验证 production BA 和流入 MAE 分别累计超过 .0001 和 .00001 的改善才更新耐心锚点。全部可定义监控耗尽耐心才早停。严格最优快照各自保存，同值保留最早。budget_limit 仅表示用完预算。

令 e0、e1 为物理 final 流入绝对误差。delta=e1−e0，正值选 0，负值选 1，相等用 fixed bit 得到 inflow 标签 k。g=|delta|，s 为完整 train42 的 FP64 平均 g，所有 split 共用。FP64 求差和归一化后权重转 FP32。每项均按 minibatch 实际行数取平均，全轮在线统计按行数加权。

|键|单行优化目标|来源|
|---|---|---|
|P_CE|CE(logits, production)|七个 v2 mlp96 原快照及概率，仅 C_1h 新复刻|
|I_CE|CE(logits, k)|新训练|
|I_GAP_CE|(g/s) × CE(logits, k)|新训练|
|I_EXPECTED_REGRET|(g/s) × softmax(logits)[1−k]|新训练|

零 gap 的代价项权重为零。全训练 gap 为零时两条代价轨迹记 no_cost_signal，单类记 degenerate_target 并列常数对照。仅三条新方法都拟合时才按 best_inflow_mae 验证值预选，严格并列按表中新方法顺序。第二快照 best_balanced_accuracy 按 production BA 选。所有训练目标均部署 logits argmax，平局选 0。每行共用同一专家的完整 raw 和 final。blend 仅为历史验证选定的固定融合对照。历史 P_CE 和新方法的 probability、route 以 `<method>_<snapshot>_probability`、`<method>_<snapshot>_route` 存储，新包对原七个 P_CE 直接引用旧 mlp96 前缀。

- classifier_history 中 online_loss、gradient_norm、update_norm 为训练在线统计，仅写入训练行。objective_loss 为固定参数重评，expected_error、expected_regret 未缩放，saturation 为 p1 ≤ .001 或 ≥ .999 的比例。旧轨迹缺少的字段留空。
- classifier_metrics 为 pooled，metrics_by_day_seed 按日采样、按日期及按采样汇总。WAPE 为百分数。production、exact、inflow 混淆矩阵为真类行、预测列。all 保留全部样本，non_exact 和 non_near 分别排除该目标对应的精确或近似平局。单类 BA、AUC 及无分母指标留空。概率按并列平均秩计算 AUC，calibration 为 10 个等宽桶的 [支持数, 平均 p1, 类 1 比例]。代价训练后的分数只作描述。
- route_regret 与 gap_cost_bins 使用硬路由。分位界限只在验证集计算，去重后按右闭区间，最高箱严格大于 q75。high_contribution、task_correct_regret 和各箱 contribution 的分母是全量支持。high_gain 为高 gap 样本相对固定专家节省的误差除以全量支持。以固定与流入 Oracle 之差为空间，兑现率、超过 TimeE 及达到 2.1 所需比例仅在空间正时计算，不截断。vs_* 为当前减对应对照，P_CE 和 I_CE 对照取验证 MAE 快照。Base 与随机 B/D 只有同日同采样历史流入 MAE。
- objective_comparison 比较 I_CE 对 P_CE 的标签变化，两个代价目标分别对 I_CE。阈值附录独立扫描 router 和各 MAE 快照的验证 p1，严格大于阈值选 1。同分整体移动，候选为观测分数、.5 和两个常数策略 force0、force1。并列优先 .5，其次距 .5 最近，再按小值。先锁定验证 inflow BA 最大及 MAE 最小阈值，再一次性读测试侧。score_gap_bins 为验证分数十分位桶。没有测试寻优。阈值变化与目标函数变化分开解释。
- REPORT、BLOCKERS、QC、源清单、数据清单、选择锁、决策清单、训练轨迹、分组明细及资源记录共同构成审阅证据。以实际支持、可追溯性和计算正确性判 QC。某种损失没有收益，不能据此否定其他输入、架构或预算下的可学习性。
