# MSTT 第二阶段单频 ST24 + PE8

每个任务从头训练 100 轮，训练采样 seed 和模型 seed 都是 42。验证和测试各用采样 seed 42–46。每个训练任务使用同频 Adaptive0 的 best-by-inflow NID。每个候选对该频率的 20 次 KMeans 做共归属和 average linkage。道路类别在所有窗口、数据切分和采样 seed 固定，类号在各任务内解释。

| 派发优先级 | 分类 | ST＋PE 参数 | 数据集 |
| --- | --- | ---: | --- |
| 1 | raw K=5 | 5,856 | 30min、1h、2h、day |
| 2 | raw K=4 | 4,704 | 30min、1h、2h、day |
| 3 | row_l2 K=5 | 5,856 | 30min、1h、2h、day |
| 4 | raw K=7 | 8,160 | 30min、1h、2h、day |
| 5 | row_l2 K=4 | 4,704 | 30min、1h、2h、day |

四个数据集分别为 `variable_30min_p5_p15`、`variable_1h_p5_p15`、`variable_2h_p5_p15` 和 `variable_day_p5_p15`。矩阵定义在 [jobs.json](../../MSTT/configs/temporal_mix_e_stage2/jobs.json)，正式配置以 [E 配置](../../MSTT/configs/time_decomposition/tod_jointhour.json) 为基准。输入先做 Value32、NID16、TOD8、JointHour8 的原 E base dropout，再拼接 ST24、PE8，以 96 维进入 T→S→FFN。ST24 按固定类号和每步 `24 * arranged_rest + slot // 12` 查表。PE8 按历史位置 0–11 查表。ST、PE 分别用 CPU generator 42、43 和原 E Adaptive32 的 Xavier-uniform bound。原 Adaptive 初始化位置消费一次等形状的全局 RNG draw。两张表使用独立的 draw，K 的变化不会推进公共模块的 RNG。初始权重的逐位相等性可在正式运行后从实际快照核对。

## GPU1 环境与准备

在 GPU1 的正常训练终端执行。下例采用已存在的本机发布根 `/data5/tzhang174/TrafficFlow`。在 GPU1 宿主环境已核对 `/data5` 和 `/mnt/cpu2Data` 均以 `rw` 挂载，当前账号对下列输入、临时、发布目录及 CPU2 归档挂载均有写权限。Codex 沙箱内这两处挂载显示为 `ro`。正式训练发布到 GPU1 本机，CPU2 挂载用于读取历史对照和回验归档。若本机发布根需要另选，替换 `TRAFFICFLOW_OUTPUT_ROOT`。

```bash
export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/worktrees/gpu1
export TRAFFICFLOW_DATA_ROOT=/data5/tzhang174/trafficflow-local/input/TrafficFlow
export TRAFFICFLOW_TMP_ROOT=/data5/tzhang174/trafficflow-local/tmp
export TRAFFICFLOW_OUTPUT_ROOT=/data5/tzhang174/TrafficFlow
cd "$TRAFFICFLOW_CODE_ROOT"

stage2_module=MSTT.run_temporal_mix_e_stage2
class_module=analysis.mstt_temporal_mix_e_adaptive0_nid_audit.single_frequency_stage2
report_module=analysis.mstt_temporal_mix_e_stage2_single_frequency.report
archive_module=analysis.mstt_temporal_mix_e_stage2_single_frequency.archive
audit_id=gpu1-adaptive0-nid-four-frequency
audit_report="$TRAFFICFLOW_CODE_ROOT/analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report/$audit_id"
audit_cache="/tmp/trafficflow-audits-$(id -u)/$audit_id"
cpu2_read=/mnt/cpu2Data/tzhang174/TrafficFlow
ops="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_temporal_mix_e_stage2_single_frequency"
class_rel=xuancheng26/training_data_3s/shared/road_classes/temporal_mix_e_adaptive0_single_frequency_v1

command -v python
python -m pip show scikit-learn
for root in "$TRAFFICFLOW_DATA_ROOT" "$TRAFFICFLOW_TMP_ROOT" "$TRAFFICFLOW_OUTPUT_ROOT"; do
  findmnt -T "$root" -no TARGET,OPTIONS
  test -w "$root" || { printf '%s\n' "需要可写目录 $root" >&2; exit 1; }
done
df -h "$TRAFFICFLOW_DATA_ROOT" "$TRAFFICFLOW_TMP_ROOT" "$TRAFFICFLOW_OUTPUT_ROOT"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv

prepare_args=(--audit-report "$audit_report" --audit-cache "$audit_cache" --source-archive-root "$cpu2_read")
```

GPU1 上已定位的原缓存为 `/tmp/trafficflow-audits-1027/gpu1-adaptive0-nid-four-frequency`。参数传入的是含 audit ID 的实际缓存目录。原 KMeans 运行使用 scikit-learn 1.9.1。已有单频包在校验来源锚点和当前数据后可复用。首次生成时逐频核对 CPU2 的原 checkpoint、取出的 NID 与缓存签名，缺失或不一致的分片只在本实验 ops 的 `classification_cache/` 重建对应的 20 次 draws。数据准备可独立执行，也可由正式入口一次完成。

```bash
# 可选。准备分类、绑定配置并检查数据与五个采样 seed 的文件。
python -m "$stage2_module" "${prepare_args[@]}" --prepare-only

# 正式入口。准备后持续调度，直到全部完成或记录实际失败。
python -m "$stage2_module" "${prepare_args[@]}"

# 如需限制允许卡，使用物理编号或 UUID，与 CUDA_VISIBLE_DEVICES 取交集。
python -m "$stage2_module" "${prepare_args[@]}" --gpus 0,2 --max-active 2
```

准备并行默认最多 4 个 worker、每个 4 线程，可用 `--prepare-workers`、`--operator-threads` 限制。训练默认每任务 4 个 CPU 算子线程，可用 `--train-threads` 设置。空卡通过计算进程、空闲显存预算和共享 UUID 锁共同判断。启动后 worker 继承 GPU 和 job 锁。调度器退出后仍在跑的 worker 会保留锁，重启会核对 PID、进程起始时间、命令及 UUID 后继续观察。

```bash
python -m "$stage2_module" --status
cat "$ops/plan.json"

# 热更新并发。使用同目录的临时文件原子更新。
printf '%s\n' '{"max_active": 2}' > "$ops/max_active.json.tmp"
mv "$ops/max_active.json.tmp" "$ops/max_active.json"

# 停止新派发。由当前 worker 完成后退出。SIGINT/SIGTERM 也进入排空。
touch "$ops/STOP"
# 恢复派发。
rm -f "$ops/STOP"
python -m "$stage2_module" "${prepare_args[@]}"

# 修复已记录的根因后仅重新排队这一项。
python -m "$stage2_module" "${prepare_args[@]}" --retry-failed --job 2h/raw/k_5

# 同身份有多个合格的发布结果时，按操作员确认的 run ID 认领。
# python -m "$stage2_module" "${prepare_args[@]}" --adopt "2h/raw/k_5=$chosen_run_id"
```

每个 job 的轮次、阶段、GPU、PID 和原因在 `status.json`，诊断日志位于 `logs/<frequency>/<preprocess>/k_<K>/<run_id>/attempt_*.log`。每个任务最多三次失败后等待人工修复。已提交 epoch 只从同一任务的 last checkpoint 恢复。已达到 100 轮的任务由标准 final phase 或 `MSTT.finish_run` 补齐。临时 run 验收通过后实际发布至本机 canonical 路径，整批训练仅在 20/20 通过正式验收时返回 0。

## 结果与监控

发布目录遵循现有 MSTT 路径合同。每个 run 保存两类最佳 checkpoint、五 seed 的验证与测试预测档案和四级监控。run 的 `class_time_package/` 保留可移植小型分类快照。重评、续跑和补齐评估从 DATA_ROOT 的标准共享路径验证分类包，并与 checkpoint 的固定 buffer 比较。在其他机器评估前，用下节的 `install` 恢复分类包到该机器的输入根。

`monitoring/class_time/` 记录表初值与哈希、首个真实训练 batch 的 shape 与梯度、每轮 ST 和 PE 的实际训练命中数及变化量、每 10 轮的表快照，以及两类最佳 checkpoint 的表快照。原 level-4 监控照常生成。正式 `class_time_errors.json` 从已归档的验证和测试预测按本任务类号计算，记录四状态的逐 seed 和 pooled MAE、分母与误差和。

```bash
batch_id=gpu1-stage2-single-v1
python -m "$report_module" --batch-id "$batch_id" --history-root "$cpu2_read"
```

完整表、QC 与清单按批次和代次在 CPU2 验收，仓库只更新实验索引和本目录的 `report/$batch_id/`。未完成任务仍显示，部分汇总返回非零。历史 E 和 Adaptive0 只读取审计记录中同频且身份匹配的 CPU2 结果。验证用于比较和选择，测试只汇报。CSV 包含各 seed 和协议均值，另有同频历史对照的绝对及相对差。归档可使用 `--archive-status` 和 `--class-archive-status` 纳入报告。

## CPU2 分类与 canonical run 归档

使用既有 SSH/rsync 通道。下例的 `cpu2_host` 为可 SSH 登录的 CPU2 alias，`cpu2_code` 为 CPU2 上含本次代码的 checkout；只在 CPU2 本机写 `/data/tzhang174/TrafficFlow`。从 GPU1 发起传输前先准备变量。

```bash
read -r -p 'CPU2 SSH alias: ' cpu2_host
read -r -p 'CPU2 checkout 的绝对路径: ' cpu2_code
cpu2_root=/data/tzhang174/TrafficFlow
cpu2_stage="$cpu2_root/stage2_transfer/$batch_id"
ssh "$cpu2_host" "mkdir -p '$cpu2_stage/classes' '$cpu2_stage/runs' '$cpu2_stage/receipts'"

local_class_sha=$(python -m "$class_module" verify --source "$TRAFFICFLOW_DATA_ROOT/$class_rel")
rsync -a --exclude='.*.install.lock' "$TRAFFICFLOW_DATA_ROOT/$class_rel/" "$cpu2_host:$cpu2_stage/classes/"
ssh "$cpu2_host" "cd '$cpu2_code' && python -m '$class_module' install \
  --source '$cpu2_stage/classes' --target-root '$cpu2_root' --status-file '$cpu2_stage/class_archive_status.json'"
remote_class_sha=$(ssh "$cpu2_host" "cd '$cpu2_code' && python -m '$class_module' verify --source '$cpu2_root/$class_rel'")
test "$local_class_sha" = "$remote_class_sha"
rsync -a "$cpu2_host:$cpu2_stage/class_archive_status.json" "$ops/"
```

每个正式 run 先从本机生成全文件 SHA256 清单，随后按 canonical 相对路径传输。CPU2 收到后核对文件和 run contract，原子安装到结果根。下例逐项归档当前已完成的任务，保留临时及历史数据。校验失败的任务可用相同清单重试。

```bash
mkdir -p "$ops/archive_receipts"
archive_one() {
  local job=$1 run_id=$2 receipt rel
  receipt="$ops/archive_receipts/$run_id.json"
  python -m "$archive_module" inventory --job "$job" --run-id "$run_id" \
    --source-root "$TRAFFICFLOW_OUTPUT_ROOT" --receipt "$receipt" || return
  rel=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["relative_path"])' "$receipt") || return
  rsync -a --relative "$TRAFFICFLOW_OUTPUT_ROOT/./$rel/" "$cpu2_host:$cpu2_stage/runs/" || return
  rsync -a "$receipt" "$cpu2_host:$cpu2_stage/receipts/" || return
  ssh "$cpu2_host" "cd '$cpu2_code' && python -m '$archive_module' install --job '$job' --run-id '$run_id' \
    --source-root '$cpu2_stage/runs' --target-root '$cpu2_root' --receipt '$cpu2_stage/receipts/$run_id.json' \
    --status-file '$cpu2_stage/run_archive_status.json'" || return
  python -m "$archive_module" verify --job "$job" --run-id "$run_id" \
    --source-root "$cpu2_read" --receipt "$receipt"
}

while read -r job run_id; do
  archive_one "$job" "$run_id" || printf '%s\n' "归档或回验失败 $job $run_id" >&2
done < <(python -c 'import json,sys; print("\n".join(j["key"]+" "+j["run_id"] for j in json.load(open(sys.argv[1]))["jobs"] if j["status"]=="completed"))' "$ops/status.json")

rsync -a "$cpu2_host:$cpu2_stage/run_archive_status.json" "$ops/"
python -m "$report_module" --batch-id "$batch_id" --history-root "$cpu2_read" \
  --archive-status "$ops/run_archive_status.json" --class-archive-status "$ops/class_archive_status.json"
```

单频分类包的独立接收命令可直接用于另一台机器。把已核验的版本目录传入 `--source`，把接收机器可写的输入根传入 `--target-root`。只接收或验证单个候选时，追加 `--job 2h/raw/k_5`。原四频审计有自己的归档入口，见 [第一阶段审计 README](../mstt_temporal_mix_e_adaptive0_nid_audit/README.md)。
