# GPU1 上的 TimeE 四分支融合续训

## 三频 A 扩展

独立的 [三频计划](../../MSTT/configs/timee_fusion4_a.json) 固定十二份父代主权重、回执和各频实验号。
只运行 1h、2h、day 各一组 A。复用下文的模型、梯度、调度、GPU1 物理白名单和准入要求。
参考上一批实测保留峰值并计入工作区，历史峰值至少留 15%。三个运行共用同一个控制锁、
调度记录和阶段。每频独立核验、训练集回放、求初值、联合训练、发布、验证审计和标定。
完整验证与按日期留一的拟合都只计未收缩 Q，三频共用一次封存和开启。每频只测原点和主轮。
30min 在开启后才回读旧批回执、逐点预测和配对矩阵，以原始封存解做 CPU 复算。

先按仓库规则核实分支、四根、物理设备、其他批次、共享锁和 CPU2 导出源，设置下文同名环境变量与线程上限。
使用本轮独立的 CTL 和会话。首次启动前提交实现并把核实过的远端 SHA 传给 BASE。

```bash
export CTL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_fusion4_a_extension_v1"
mkdir -p "$CTL"
tmux -L tf-fusion4-a new-session -d -s fusion4-a 'python -B -u -m MSTT.run_timee_fusion4_a start --baseline "$BASE" > "$CTL/controller_$(date -u +%Y%m%dT%H%M%S).log" 2>&1'
python -B -m MSTT.run_timee_fusion4_a status
```

先检查 state.json、exits、进程启动时钟、UUID 和控制锁。原控制器退出后，在同一环境执行
`python -B -u -m MSTT.run_timee_fusion4_a resume`。兼容修复须审查并提交，追加
`--compatible-from "$PREVIOUS_CODE_SHA"`。保留原有训练工作目录和批次，已通过阶段按依赖复用。

每频训练在 timee_fusion4_a_v1 下。initial 保存训练初解和父代身份，validation 保存轨迹，
calibration 保存逐点验证与拟合，origin 和 test 保存原点与主轮，score 保存逐点测试，review 独立复核。
30min 的 reuse 代次只保存本轮派生证据。联合 seal 和 summary 分别保存全批封存与等权配对、执行和验收。
主比较 0_cal−A、0_cal−A_cal 取左减右，在连续 Q 和双方 R2 两种口径下分别计算。
汇总后审查原件，将中文结论写到本批 scratch/reviewed.md，在空 CUDA_VISIBLE_DEVICES 下执行
`python -B -m MSTT.run_timee_fusion4_a deliver`。核查总报告、四个单频附表和本批索引，
单独提交后执行 `python -B -m MSTT.run_timee_fusion4_a confirm` 核验每条回执及提交内容。

也可直接从标准输入读取已审阅的 UTF-8 Markdown，无需向任务目录另写草稿。正文须含本批 ID。
先核对正文和 SHA-256，交付和提交后确认均使用同一份原文与预先记录的摘要。

```bash
python -B -m MSTT.run_timee_fusion4_a deliver --review-sha256 "$REVIEW_SHA" < "$REVIEW_MD"
# 审阅并单独提交报告和索引后
python -B -m MSTT.run_timee_fusion4_a confirm --review-sha256 "$REVIEW_SHA" < "$REVIEW_MD"
```

## 原 30min 四组

仅用于 [30min 配置](../../MSTT/configs/timee_fusion4.json) 中的四组。同一批次先只读核对四份来源与历史提交，重新计算训练有效窗的漏观比例和联合初值。模型参数互不共享。R 的零缓冲区仅在原始 prior 主权重严格加载时启用。六通道末片在门控之前去除，补零在门控之后，十二步身份不变。输入干预同时核对原始和投影输出。

T、R 每步在更新前 eval 预测，脱离梯度后进入 F。H/L 各自看全路，只对责任路计入最终流入绝对误差，分别除以实际窗数乘 1406。梯度在分支间无依赖，按序释放图，标量累计两项梯度。额外的 J 由原生四状态目标计算。A 仅 F，B 加两个专家 J，C 加 T、R 两项 J，D 加全部 J。分支随机流从 42 的 Philox 序列起点按 TRHL 相隔 2^52，额外前向不进入训练流。网络分别裁剪及 AdamW，K 和 λ 使用独立 Adam 后限幅。最后统一更新。每组十个更新轮，前五轮预热，第六轮峰值 1e−5。全网五抽样验证 Q 选最早最小的主轮，副轮用组内总目标。另列包含第零轮的最优轮。

## 操作

仅在已授权的 GPU1 工作树和本机 trafficflow 环境中使用。核对主机、同机锁、活动批次、四根、NFS 导出与系统挂载配置、磁盘和显存。BASE 为开工时已抓取核实的远端提交。先独立确认实际的 CPU2 导出，再将其赋予 TRAFFICFLOW_CPU2_MOUNT_SOURCE。保留管理员可见性约束。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
: "${TRAFFICFLOW_CPU2_MOUNT_SOURCE:?verify CPU2 export first}"
unset TRAFFICFLOW_RESULT_REL MSTT_AFR_DIRECT TRAFFICFLOW_AUDIT_GENERATION TRAFFICFLOW_AUDIT_SOURCES TRAFFICFLOW_EVIDENCE_MAP
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CTL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_fusion4_30min_v1"
mkdir -p "$CTL"
export BASE
tmux -L tf-fusion4 new-session -d -s fusion4 'python -B -u -m MSTT.run_timee_fusion4 start --baseline "$BASE" > "$CTL/controller_$(date -u +%Y%m%dT%H%M%S).log" 2>&1'
python -B -m MSTT.run_timee_fusion4 status
```

控制器不分配 GPU。物理 4–7 的固定 UUID 与授权范围取交集，批次自始至终至多四卡，每卡一个任务。约每 2 秒采样，先空卡后低利用率卡。近 60 秒的 PID 和启动时钟必须一致，均值至多 25%，峰值至多 65%，每个驻留作业预留至少 2 GiB、20% 或八倍实测摆幅三者中的最大值。检查短期增长和独立安全余量 2 GiB。按同机单图约 4.2 GiB 分配峰值、6.8 GiB 保留峰值，分开限制推理、双专家及四分支首批，已测峰值至少留 15%。锁内再查，全 UUID 锁由最后一个用卡子进程持有。监测到驻留变化、显存压力或明显竞争时撤回受影响任务。state.json 中按任务记录命令、PID、启动时钟、锁、阶段和首次退出。progress、device、exits 以及 scratch 下的 logs 和 telemetry.jsonl 用于核查。

控制器断开后检查批次锁、原进程及退出回执。无活控制器才用下列恢复命令，兼容修复才加上一执行版本。原运行号下 resume.pt 保存所有模型、优化器、调度器、随机流、当轮顺序、步号和历史。已完成的训练不因发布、审计或交付失败而重算。测试开启后禁止续训。

```bash
python -B -u -m MSTT.run_timee_fusion4 resume
python -B -u -m MSTT.run_timee_fusion4 resume --compatible-from "$PREVIOUS_CODE_SHA"
```

## 归档与验收

同一批次在 `report/<批次ID>/30min/` 下有四份相互链接的中文报告。主报告 `REPORT.md` 收录结论、关键对照、来源与 CPU2 原件位置。`validation.md` 和 `comparison_report.md` 分别展开验证和封存测试的日期配对、分组和物理指标。`full_report.md` 展开各轮训练与梯度证据。交付前核对生成的整套附表，提交后按四份文件的摘要与各条索引逐一确认。

每组独立发布到对应实验的 training/seed_42 下，验证与终评各在 audit 下单独验收。联合 initial、seal、origin、score、review 分代存于 CPU2 的 audits/mstt_timee_fusion4/批次/products/report/all 下。验证期每组每轮保存五抽样四状态 final 和 raw、日期、时槽、道路、X、Y。封存主轮、验证排序、所有重标定、留日和配对策略后，回读开启回执才打开测试。验证指标和测试指标独立重读，使用另一种 FP64 代数形式和支持平面下界检查。只对验证拟合后处理。表格生成后审读原件并在 scratch 下写 reviewed.md，逐项确认索引与报告，精确本地提交后 confirm。入口不自动提交或推送。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -m MSTT.run_timee_fusion4 deliver
python -B -m MSTT.run_timee_fusion4 confirm
```
