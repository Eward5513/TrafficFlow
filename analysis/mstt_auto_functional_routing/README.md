# GPU4 自动学习样本分配

> 常规交付只在现有报告路径写 Markdown，并更新本工作树的实验索引。原件、清单和 QC 在 CPU2 逐文件核验。原有本地提交选项只覆盖本批报告和索引，不推送。另行明确授权的单批审计数据例外见根目录 AGENTS.md。

研究问题是训练时按物理误差分配专家，能否让只看输入的路由器在新窗口上优于固定随机分配。只运行下表的 20 个条件。各列为 5%–15% 渗透率的波动频率，观测键均为 `p5_p15`。表内为队列键，按行依次派发，不等一行全结束。

|组别|30min|1h|2h|day|
|---|---|---|---|---|
|A shared152|A_30min|A_1h|A_2h|A_day|
|B ffn_random|B_30min|B_1h|B_2h|B_day|
|C ffn_competition|C_30min|C_1h|C_2h|C_day|
|D head_random|D_30min|D_1h|D_2h|D_day|
|E head_competition|E_30min|E_1h|E_2h|E_day|

`plan.py` 解析 `MSTT/configs/auto_functional_routing/*.json`，生成固定 run_id、数据与日期清单、参数、正式路径及相对路径。Base_TimeE 只读复用历史时间表征 E，SHA 线索取自 `analysis/mstt_time_decomposition/report/raw/metadata/run_evidence.json`。身份或口径不合格时仅缺少对应比较。Base 的重新构造不用于初值配对。

## 协议

- 从 `tod_jointhour.json` 的 AllSpC2All、Adaptive32、单层 TSF、投影监督 all 派生。输入 12 步，重建最后时刻。model seed 与训练采样均为 42，训练 100 epochs，无早停。验证和测试均用采样 42–46。主权重取实际路由五个验证 inflow MAE 的非加权均值最小者，第二套取验证任务损失均值最小者。并列取最早，包括前五轮。
- `MSTT/model/functional_routing.py` 从同一个 FFN176 初始化截取 A 的前 152，或 B/C 的共享 128 与两个独立 24。D/E 保留 176，共享 head RMSNorm，用隔离种子 20261212 在原 linear 上加减标准差为 0.01×RMS(W) 的噪声。C/E 的 96→16→2 路由器用隔离种子 20261213。每个候选都经历对应 hidden 和 raw 的守恒投影。
- `MSTT/functional_routing.py` 对每个道路窗口生成一个 bit，使用 UTF-8 字节串 `afr_v1|route_seed=20261212|<edge_id>|<YYYY_MM_DD>|<slot>`，无空格，slot 为十进制无前导零。取 BLAKE2b 默认 64 字节摘要按大端解读的最低位。日期由 split 清单和跨日重置位置确定。12 步共用一条路由。
- 四通道生产任务损失为 final 物理 MAE 加 0.5 倍 raw 物理 MAE，零值计入。B/C/D/E 第 1–5 轮两候选各半，第 6–100 轮 B/D 用固定 bit，C/E 用损失较小者。差值不超过 `1e-6*(1+max(abs(L0),abs(L1)))` 的训练平局交给同一 bit。C/E 从首轮加 0.1×CE，输入分别为 FFN 前归一化或 head 归一化后按时间平均的 detached 特征。部署走 argmax。主干和 router 同用一个 AdamW 和全局 clip5。
- `MSTT/monitor_functional_routing.py` 在旧完整监控上追加全训练流计数、每步范数的 epoch 均值、探针切换率和连续十轮低于 1% 标记。两候选始终密集执行，包括 B/D 后期。任务分配数表示获得任务监督的道路窗口数，预热期每支各计一次。AdamW 位移与裁剪前梯度分列。route 是训练态在线计数，validation_route 是本轮模型在五个验证采样上的部署计数。历史 epoch 从 0 起，报告从 1 起。
- `run_task.py` 对主 checkpoint 进行单次主干双候选回放。分片按 split、seed、最多 256 窗口保存，含物理 raw/final、目标、输入分箱字段、索引及适用的路由、logits、任务损失。标准训练 archive 仍为每个 seed 和 split 一个文件。训练数据只用 seed 42。固定面板由日期与时隙确定，分别对三段各取最多 8 窗口，逐窗口运行。功能分析比较共享分支消融、两类交叉选择、同一 spatial QKV/O 与 projection 参数上的任务梯度。
- `aggregate.py` 在 CPU 使用相同候选得到 actual、force_0、force_1、flip、permuted、oracle_task、oracle_inflow。置换按日期和时隙的 SHA256 派生 PCG64，保持窗口内占比。两种 oracle 用各自精确最小值，完全相等才用 bit。损失差四分位边界来自冻结训练面板，观察量边界来自完整训练的最后观测步。WAPE 为百分数，相对差以右侧基准为分母，按比值存储。
- `report.py` 写中文 REPORT.md、QC.json、BLOCKERS.md 及按采样、日期和组别的长表。除指定配对外，跨模型和频率的类别对齐只在验证集决定是否整体换号，原编号一致率也保留。五种采样只衡量观察变化，单模型种子不能证明训练收益稳定。

## 运行和恢复

[机器说明](MACHINE_CONTEXT_GPU4.md) 记录采集时的设备、路径与未验证项。控制器沿用 `task_runtime.gpu_lock_dir()`，锁外所有本轮运行文件写 CPU2。通过 `MSTT/train.py` 的 direct_final 跳过 begin_task、镜像和复制发布。输入不写验证缓存。进程临时目录、日志、收据、状态和失败证据均在 OPS，预测和模型权重直接写唯一正式 run。挂载源、类型、目标或设备改变时停止写入，不能写状态时检查终端和最后一次心跳，恢复挂载后以相同批次继续。

每 20 秒检查一次。空闲且至少 12000 MiB 可用的卡在共享 UUID 锁内复查，子进程持锁至退出。所有训练、收尾与 GPU 审计合计最多四项，每项 8 线程。训练清空后运行深度审计，CPU 汇总最多 2×12 线程。limits.json 可下调并发、CPU 与内存上限，设并发 0 暂停对应派发。总线程受 96、affinity 和 cgroup 限制。缓存上限每项 128 GiB、总计 512 GiB 及启动可用内存的一半，另预留每项 24 GiB 工作空间和全机 max(64 GiB,20%) 安全余量。按需驱逐额外验证 seed。12 小时仅为训练容量估算，ETA 按观测到的轮时和最大并发推算，不含后续排队、收尾和深度审计。

恢复时先接管存活进程并等其退出，核对 PID 与启动 ticks。每项每阶段最多三次失败尝试，资源等待不计入。未完成训练按 last 恢复，已达 100 轮的 last 只补结束流程，无 last 时按 finish_run 补缺。损坏且无法恢复的未完成自有目录保留在 OPS/failed，原条件和 run_id 不变。阶段 marker 校验配置、数据、窗口、权重和分片身份。退出 0 表示指定流程完成，finish 单独完成后状态为 audit_pending。退出 2 表示存在缺口，退出 3 表示按 STOP 停止。启动参数、环境或锁错误以非零退出。

`common.py` 列出各阶段依赖，按相对路径和文件 SHA256 计算实现指纹。GPU 回放、CPU 汇总和报告开始时记录指纹，写入 `audit.json`、`cpu.json` 和 `artifact_manifest.json` 前再次比对。缺少指纹或指纹不符时，该阶段及下游需要重建。每次成功写入都有独立的 generation，即使结果数值相同也会更新下游依赖。单改报告只重建报告，单改汇总复用 GPU 分片。训练清单和权重身份不含审计指纹。仅报告模式将过期上游列为缺口。

在 GPU4 宿主机的 Bash 中使用以下环境。这里给出的批次名为 `timee_afr_v1_gpu4`，后续命令沿用同一批次。先进入固定工作树。

```bash
eval "$(/mnt/gpu2Data/tzhang174/env/miniforge3/bin/python -m conda shell.bash activate /mnt/gpu2Data/tzhang174/env/trafficflow)"
export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/worktrees/gpu4
export TRAFFICFLOW_DATA_ROOT=/data/tzhang174/trafficflow-local/input/TrafficFlow
export TRAFFICFLOW_OUTPUT_ROOT=/mnt/cpu2Data/tzhang174/TrafficFlow
export TRAFFICFLOW_TMP_ROOT=/data/tzhang174/trafficflow-local/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$TRAFFICFLOW_CODE_ROOT"
PY=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
B=timee_afr_v1_gpu4
R="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s"
OPS="$R/operations/mstt_auto_functional_routing/$B"
AUDIT="$R/audits/mstt_auto_functional_routing/$B"
AFR=("$PY" -B -u -m MSTT.run_auto_functional_routing --batch-id "$B" --max-gpu-jobs 4 --poll-seconds 20)
launch_afr_gpu4() {
  local log="$OPS/launch_$(date -u +%Y%m%dT%H%M%SZ).log"
  nohup setsid "${AFR[@]}" --stage all "$@" </dev/null >>"$log" 2>&1 &
  disown "$!" 2>/dev/null || true
  printf 'launch_log=%s\n' "$log"
}
```

确认 CPU2 挂载正常且没有同批次进程和清单后首次独立启动。用 `scheduler.pid` 和 `status.json` 核对最终 PID、启动 ticks、命令行及心跳推进。

```bash
mkdir -p "$OPS" && launch_afr_gpu4
```

在另一个终端设置上面的变量后查看状态、等待原因、ETA 和日志。

```bash
cat "$OPS/status.json" "$OPS/heartbeat" "$OPS/limits.json"
tail -n 20 "$OPS/scheduler.log" "$OPS/controller.log"
ls -lt "$OPS"/*.log "$OPS/receipts"
tail -n 10 "$OPS/resources.jsonl"
```

暂停派发用下列命令。已有进程会继续执行，控制器等它们结束后以 3 退出。

```bash
touch "$OPS/STOP"
```

控制器退出后恢复同一清单。异常退出且没有 STOP 时直接使用第二条命令。

```bash
if [ -f "$OPS/STOP" ]; then mv "$OPS/STOP" "$OPS/STOP.$(date -u +%s)"; fi
launch_afr_gpu4 --resume
```

需要分阶段补全时单独选用以下命令。finish 仅收尾，audit 接着完成全量与面板审计、汇总和报告，report 仅从现有合格分片和表重新生成报告。

```bash
"${AFR[@]}" --resume --stage finish
"${AFR[@]}" --resume --stage audit
"${AFR[@]}" --resume --stage report
cat "$AUDIT/QC.json" "$AUDIT/BLOCKERS.md" "$AUDIT/REPORT.md"
```

## AFR v5

[完整时序路由与两阶段独立 TSF](oracle_learnability/temporal/README.md)
固定原 C/E 预测器，比较 40 条轻量、8 条 T-MAE 和 2 条 T-CE 轨迹。
GPU4 独立入口按对象共享内存，最多同时用四卡，50 条全部必跑，卡时仅作统计。分侧审计与本地结果提交由同一入口完成。

## CPU2 冻结候选审计

[专家功能分化、选择性切换与错误定位](oracle_learnability/expert_function/README.md)
只读配对 v5 的物理候选、原始窗口和路由决策。在八对象验证锁全部完成后读取测试标签，
分别报告道路默认、动态切换和双候选后置选择的收益，并定位高代价错选。

## GPU4 双专家离线特征回归

[独立第二阶段方案、八个条件与操作手册](stage2/README.md) 使用固定 v5 归档的投影后物理流入候选，
从头训练 Stack-C / Stack-E。对照仅在每日 slot 22–287 重算。正式执行和结果提交需另行授权。
