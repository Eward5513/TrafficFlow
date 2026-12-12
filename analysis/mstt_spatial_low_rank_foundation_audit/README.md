# GPU1：E 空间低秩训练与机制审计

本目录是流水线源码，不是实验结果。实施基线 `ba5a0fa` 相对 `52377a5` 仅多了 Stage 2 主机挂载说明。LR72 不需要切换分支、CPU2 的 Python 包或 class-time 数据包。

## 审查后启动

在 GPU1 固定 checkout、原 MSTT 训练环境中运行。`TRAFFICFLOW_CODE_ROOT` 指向本 checkout；`TRAFFICFLOW_DATA_ROOT` 需能读 `xuancheng26/training_data_3s`；**`TRAFFICFLOW_OUTPUT_ROOT` 与 `TRAFFICFLOW_TMP_ROOT` 必须在执行环境内可写**。报告导出还需要 checkout 中本报告目录可写。不要根据 Codex 沙箱的挂载权限推断训练主机的权限。检查 `findmnt -T "$TRAFFICFLOW_OUTPUT_ROOT"` 和 `df -h "$TRAFFICFLOW_TMP_ROOT" "$TRAFFICFLOW_OUTPUT_ROOT"`。所有外部子进程使用当前解释器。

```bash
cd "$TRAFFICFLOW_CODE_ROOT"
campaign=spatial-lr72-e-gpu1-v1
python -m MSTT.run_spatial_lowrank72 --plan
python -m MSTT.run_spatial_lowrank72 --preflight --campaign-id "$campaign"
python -m MSTT.run_spatial_lowrank72 --run --campaign-id "$campaign" --gpus 0,1,2,3,4,5,6,7 --audit-slots-per-gpu 2
```

`--plan` 只解析显式清单和 CPU 预算；`--preflight` **会用 GPU**。`--run` 本身包含预检，可以省略单独预检。若未传 ID，入口打印新 ID；同一批务必保留这个 ID。标准输出的结束状态为 `COMPLETE` 时返回 0，有缺件返回非零。下面是按需使用的独立命令，不是要依次启动的脚本：

```bash
python -m MSTT.run_spatial_lowrank72 --status --campaign-id "$campaign"
python -m MSTT.run_spatial_lowrank72 --stop-dispatch --campaign-id "$campaign"
python -m MSTT.run_spatial_lowrank72 --resume --campaign-id "$campaign"
python -m MSTT.run_spatial_lowrank72 --audit-only --campaign-id "$campaign" --audit-slots-per-gpu 4
python -m MSTT.run_spatial_lowrank72 --report-only --campaign-id "$campaign"
```

`--stop-dispatch` 只停止派发，已启动的 worker 自行收尾。恢复沿用冻结的运行 ID 和资源设置。`--audit-only` 不训练，要求已有输入和数学 QC；有遗留训练 worker 时应先恢复原 controller。`--report-only` 只读已产生的实验数据，重验身份/覆盖并写新版报告，不派 GPU。掉电后需手工 `--resume`，不安装开机服务。

## 实验和预检

- `MSTT/configs/spatial_lowrank72/jobs.csv` 是唯一派发源：九组、每组 S/D × 30min/1h/2h/day。按行生成每个任务独立的可移植配置；既不重训历史 E，也不改变后续组以追逐早期成绩。
- 继承 `MSTT/configs/time_decomposition/tod_jointhour.json`，替换历史绝对输出路径、频率和空间机制。六输入重建最后时间片四状态、单层 T→S→FFN、adaptive32、状态/速度融合和守恒投影不变。训练/模型 seed 均为 42；验证和测试各有五个**观测** seed。主 best 按五次 projected inflow 的原单位验证 MAE 等权平均选择；by-loss best 由原生流程分别完成评估。
- 全模型 dense 初始化结束后才转换。每头 CPU float64 平衡 SVD，截取相同前缀；Q/K 各为 `96×r×24`，VO 是单头联合 `96×r×96`，先在发送端进入 r 维再聚合，写回后四头相加。只有动态路径有独立 `96→8→4r` router，末层零初始化，Q/K/VO 的私有种子分别为 1042/1043/1044。QK-Norm 和全图 softmax 的宽度仍为 24；本轮不降低全图注意力的二次复杂度。
- 预检用历史冻结的 2023 年窗口身份与真实 loader 对齐；同频校验五个输入 scaler，跨频校验物理标签、目标 scaler、日期和节点。30min 训练标签按 `(平均 inflow, node ID)` 排三等分，从三层固定抽 22/21/21 个 probe。历史 E 目录按 catalog 的四个 run ID 和当前 resolver 定位；SHA、选模协议、配置或数据不匹配只阻断涉及该基准的比较。
- 固定训练窗检查初始化 S/D、r24 对 dense、真实前向与捕获、优化器参数集合、SVD 前缀、参数计数和宽度不同的 SDPA。`atol=1e-5, rtol=1e-4`；不自动放宽。训练初始化及第 1/5/10/20/40/60/80/100 轮在固定训练日期的三个时段保存探针，恢复训练模式与 RNG。监控的因子更新不可直接解释成 dense 参数空间的更新强度。

## 资源与恢复

controller、job、全机 GPU UUID 三层锁相互独立。只在继承的可见范围内选择指定物理卡，检查外部 compute PID、实际显存和预留，取 UUID 锁后重查。每个训练独占一张卡；原生评估、Level4、验收和发布都是训练 job 的一部分。整批训练进入终态后才派专项审计。单卡的普通审计共享**同一个**卡锁 FD，通过独立 job FD 区分槽；代表矩阵、VJP、benchmark 独占。benchmark 固定请求列表的第一张可见卡，使 E/S/D 在同卡测量。benchmark 为 batch1/16、预热20、同步计时100次；batch16 OOM 单列容量，不替换成小 batch。

总预算为 min(120, max(1, affinity/cgroup 可用 CPU − 8))。每个 worker 在导入数值库前固定 cpuset、BLAS/torch 线程，继承逐核心锁；不同类型不能叠加超出预算。下表为 128 CPU、8 卡且资源足够时的上限，并非实测吞吐。

| 类型 | 最大并发 | 每 worker 线程 | 单独运行的线程数 |
|---|---:|---:|---:|
| 四频 preflight | 4 | 8 | 32 |
| 训练/原生收尾 | 8 | 8 | 64 |
| 普通 GPU：2/4 槽 | 16/32 | 5/3 | 80/96 |
| GPU 重放、代表窗、VJP | 8 | 8 | 64 |
| 固定 UUID benchmark | 1 | 4 | 4 |
| CPU 轻/中/重分片 | 24/12/8 | 5/8/15 | 120/96/120 |
| 最后报告 | 1 | 至多 4 | 4，不与本批 worker 并行 |

四槽要等同卡同阶段峰值收据，队列共享 RAM/CPU 准入；普通审计 OOM 仅下调该阶段该卡槽数。原训练不换 batch/精度；历史 E 使用的 CPU 线程数可能不同，训练耗时不是结构加速比。不要删除活动锁。可在 controller 停止时调整 control 下 resources.json 中的 train_threads、preflight_threads、heavy_threads（1–15）。

历史来源可通过 `--baseline-root /只读盘/xuancheng26/training_results_3s` 指定（不是 TrafficFlow 根）。顺序为 canonical、指定根、原 catalog source/staged；按 SHA 校验后仅复制必要文件到 TMP 的 trafficflow/baseline_cache。来源收据在 baseline_history；缺 E 不阻断训练。补回后运行 `--audit-only --retry-failed`。损坏审计目录隔离后按阶段重建。缺失历史训练轨迹不伪造：发布阻断，仍可用通过身份核验的权重做后验分析。

SVD 与 VO 模板乘法在固定单线程 CPU 中完成。首次更新前比对 run 绑定的 expected_init，resume 比对原始收据；快照散列随 epoch history 提交。训练 batch16 真实反传、batch32 前向仅在用户运行 preflight 时发生。窄 VO 的 SDPA 将 r 维 V 零填充至 24 后切回，不增加有效参数；测试误差门限不放宽。GPU fallback 只补缺归档，从 batch32 开始，CPU 按原生统计逐 seed 对账。

每个可恢复子任务最多三次实际启动。先读状态、`logs/<job>/<token>/worker.log`、`phase.json`、`exit.json` 判断故障；非法身份或数值 QC 应先修原因。`assess_run` 决定同 ID 恢复 optimizer/scheduler/RNG、零新增 epoch 收尾、仅 finish 或仅 publish。切勿用新 run ID 搬运已训完结果。训练科学配置或核心实现变更应另开 campaign；审计方法、数据或 checkpoint 身份改变则分片地址改变，旧结果保留。不要在尚有活动 worker 时更新 checkout。

## 审计及产物

| 阶段 | 科学单位与边界 |
|---|---|
| full | 所有合法验证/测试窗口 × 42–46。优先复用 checkpoint 绑定的 raw/final 原单位归档；按日、时段（包括其他时段）、道路层和状态统计误差、负值、守恒与相对部分观测的缺口。|
| description | 每模型 60 个训练、60 个验证、75 个测试窗。逐头/路径的权重、门、pre/post QK、V/聚合、共同输出、Gram 谱及完整 key 集合上的注意力统计。条件矩阵仅在 target-step 的 64 个 probe 道路计算。|
| interventions | 仅 36 个动态模型，27 个 seed42 深度窗。native 只记一次；identity、模型自己的训练 global/road/period 均值、同 split/seed/period 日期循环移位及另外两个时段 donor。QK 分 all/q/k，QKVO 分 all/q/k/vo/qk。完整预算 972 native + 14,364 非 native。|
| representatives | 每模型验证/测试最早日期各三个时段，保存 target-step 全图 logits/A、窄 latent、96 维头输出。rank64 随机截断谱不是 A 的精确秩。|
| gradients | eval 关闭 dropout，保留 autograd；60+27 窗上真实训练 objective 和物理 inflow，另在 27 窗补三状态。每个 VJP 核对原生输出；静态环境梯度在当前函数点用零扰动求取，切空间是 `PU G + G PV − PU G PV`，不是交集。动态主梯度不 detach 门，不用平均门代替。|
| report | 先写 validation-only 决策，再读测试比较。报告 D−S、相对 E、秩与作用路径的配对差；日期等权与 pooled 指标分开。2000 次日期 cluster bootstrap 是有限日期的描述区间，不是跨训练种子显著性。|

最多 76 个主 checkpoint：14,820 个描述窗、456 个代表窗、19,380 条梯度、15,336 条核心门评分。以 **model/window/objective 或 family/target/donor 实际主键集合** 验收，缺失模型仍计入预期全集。静态/E 没有 router 是设计上的 `NOT_APPLICABLE`，不是缺数据的替代状态。`COMPLETE` 是工程验收，不代表低秩有效、门有用或找到独立专家。

- 控制：`$TRAFFICFLOW_TMP_ROOT/trafficflow/control/spatial_lowrank72/<campaign>/`：冻结配置、源版本/哈希、运行 ID、机器与数据收据、配对 QC、donors、任务状态、日志和历史尝试。
- 训练：现有 `training_results_3s/datasets/.../spatial_lr72_e_<variant>/seed_42/<run_id>/`，正式路径见 `experiment_manifest.json`。训练 TMP 发布后可由原契约清理。
- 审计：`$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_spatial_low_rank_foundation_audit/<campaign>/<model>/<stage>/<identity>/`。JSONL 分片、矩阵、梯度向量及 receipt 不进 Git；report 复验 SHA 与键，不以空文件代替验收。
- 报告：外部 `reports/<revision>/` 保存原表与重数据索引；所有审查表导出至 checkout 的 `analysis/mstt_spatial_low_rank_foundation_audit/report/gpu1/<campaign>/revisions/<revision>/`。每个文件严格小于十进制 100 MB，默认 90 MB 拆分；CSV 各 part 含相同 header，按 manifest 顺序跳过重复表头读取。JSON 超限按带路径的完整记录拆分。细节与 SHA 见 revision 内 `report_export_manifest.json`；只有通过 QC 才更新 LATEST。checkpoint、预测归档、梯度向量、N² 原矩阵不入 Git。

未来正式生成后，人工检查（不属于本轮执行）：

```bash
dir="analysis/mstt_spatial_low_rank_foundation_audit/report/gpu1/$campaign"
revision=$(jq -r .revision "$dir/LATEST.json")
python -m analysis.mstt_spatial_low_rank_foundation_audit.export "$dir/revisions/$revision"
git status --short -- "$dir"
git add -- "$dir/revisions/$revision" "$dir/REPORT.md" "$dir/LATEST.json"
git diff --cached --stat
git commit -m "Publish reviewed LR72 report $revision"
```
