# GPU1 分流量独立专家和全参数微调

[计划和只读回执摘要](../../MSTT/configs/timee_flow_specialists12.json)与
[系数和比较清单](design.py)在训练前绑定到一个批次。Low703 和 High703-FT 各四频，
Q0–Q3 各一套，仅 30min。每项全路输入、独立完整 TimeE，责任路上使用原生四状态投影损失。
L 和 Q 从头，F 仅严格复制同频 E 的模型状态，峰值学习率 0.0001。
F 在首次更新前以五抽样真实验证核验复制，恢复 RNG，起点不参加选轮。
主副分别按责任组验证流入和训练目标取最早最小轮。保存原始梯度、样本顺序、主副及最后检查点。

## 启动和接管

使用 GPU1 的 trafficflow 环境和 exp/mstt-functional-routing 工作树，先核实主机、分支、
未提交变更、活动任务和全机共享锁。按本机配置核实 CPU2 的 NFS 导出、可写权限及容量。
本入口只接受正式输出已在 CPU2 的原位发布，先依据系统挂载配置和已知回执独立设置
`TRAFFICFLOW_CPU2_MOUNT_SOURCE`。保留原授权设备范围，不将可见性缩成首批四张。
确认这个实验没有活跃批次或重复训练后，在实现提交上执行一次。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
: "${TRAFFICFLOW_CPU2_MOUNT_SOURCE:?verify CPU2 export first}"
unset MSTT_AFR_DIRECT TRAFFICFLOW_RESULT_REL
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FLOW12_CONTROL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_flow_specialists12_v1"
mkdir -p "$FLOW12_CONTROL"
tmux -L tf-flow12 new-session -d -s flow12 'python -B -u -m MSTT.run_timee_flow_specialists12 start > "$FLOW12_CONTROL/controller_$(date +%Y%m%dT%H%M%S).log" 2>&1'
python -B -u -m MSTT.run_timee_flow_specialists12 status
```

同一控制目录只有一个调度器。state.json 记录授权物理卡、批次、阶段、进程启动时间、
预留和退出，device 和 exits 保留任务使用设备与退出凭证。子进程原样继承物理 UUID
文件锁，CPU 阶段隐藏 CUDA。初始合计至多四卡，首次用卡任务退出并确认释放后，
同轮重扫，后续根据全部授权卡的可获得性和资源余量派发，不再套用四卡上限。
日志在 logs，进度在 progress。断连先检查进程、心跳及锁，控制器已退出才在同一环境接管。

```bash
python -B -u -m MSTT.run_timee_flow_specialists12 resume
python -B -u -m MSTT.run_timee_flow_specialists12 resume --compatible-from "$PREVIOUS_CODE_SHA"
python -B -u -m MSTT.run_timee_flow_specialists12 resume --audit-only
```

续接不更换批次。仅在已复审确认后继提交与既有产物兼容时传此前执行 SHA。若模型、数据或
拟合协议失效，隔离受影响证据并重新封存，披露既有测试暴露。选模后仅补回放和下游。
训练中的 last_checkpoint.pt 恢复优化器、学习率、RNG、历史和监控，F 的初值锚点始终为 E。
仅补联合评分要求全部发布完成。发布或索引失败按原运行号续接。

## 封存、回放和交付

预检使用 defer_test，测试成员只核对清单、长度和摘要。验证回放逐项归档，
按频率锁定直接解。所有直接解完成后引入验证历史先验和固定 c、K、λ。
原 High703 记 S，冻结 A/B/C 的责任端点取 assigned_replay 中 F 字段，交叉核验专家主最佳 pair。
四频共 36 个系数范围，直接与修正各做完整及四折留日，共 360 个解。
结合全部十二项选模、来源和容差原子写入 freeze.json，回读后生成 opening.json 才可开放测试。
测试主口径为 FIX 和 transfer，recal 与双方观测下界只作诊断。所有组合只引用同一批冻结比例。
每项验证、训练、终评各一份回执，另有联合封存、同卡计时、评分和独立复核。
正式路径由 data_root 和 task_runtime 构造。审计原件以 manifest.json 关联，详情见 schema.json 和回执 files。

控制器 verified 后在同一环境执行 CPU 复核与补交。review 读取 CPU2 正式逐点文件，
用独立的加权排序和另一种融合公式复算全部解、完整验证、留日、测试分块与观测下界。
draft 写入仓外 narratives/draft。逐份审阅原件，在 narratives/reviewed 写入 all.md、
30min.md、1h.md、2h.md 和 day.md 的中文研判。deliver 核对草稿并合并本批索引。
确认五份报告与索引的字节、内容及范围，单独本地提交后执行 confirm 绑定 40 个验收记录。
任一阶段可从有效回执接续，不重训，不自动提交或推送。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -u -m analysis.mstt_timee_flow_specialists12.tables review
python -B -u -m analysis.mstt_timee_flow_specialists12.tables draft
python -B -u -m analysis.mstt_timee_flow_specialists12.tables deliver
python -B -u -m analysis.mstt_timee_flow_specialists12.tables confirm
```
