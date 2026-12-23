# TimeE-High703

GPU1 的独立批次使用 [固定方案](../../MSTT/configs/timee_high703.json)。
四个频率仅改变数据集。每频按原 TOD8 + 联合小时8 TimeE 的 RNG、配置与原生训练器从头训练 100 轮。
模型、训练抽样、日程分别为 42。所有路参与前向。只取训练期固定 C2+C3 道路，
在物理尺度对投影后四状态 MAE 和半权投影前四状态 MAE 求和。
五抽样高半流入 I 与四状态目标 J 分别取最早最小轮。原 E 仅作同频只读对照。
控制器不调用旧训练队列。通用 train、evaluate、finalize 不能接管本批次。

## 启动与接管

使用 GPU1 配置的 trafficflow 环境和固定工作树。先检查本机四根、CPU2 的 NFS 源、挂载点和可写空间，
在确认正式输出根确为 CPU2 后设置环境。不要将未经核验的当前挂载当作预期来源。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
unset MSTT_AFR_DIRECT TRAFFICFLOW_RESULT_REL
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HIGH703_CONTROL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_high703_full_v1"
mkdir -p "$HIGH703_CONTROL"
tmux -L tf-high703 new-session -d -s high703 'python -B -u -m MSTT.run_timee_high703 start > "$HIGH703_CONTROL/controller_$(date +%Y%m%dT%H%M%S).log" 2>&1'
python -B -u -m MSTT.run_timee_high703 status
```

全批单控制器持有 batch.lock。子进程继承共享物理 UUID 锁、四槽之一和单卡可见性。
CPU 工序隐藏 CUDA。state.json 记载作业、CPU 核、心跳、原始及兼容代码、路径与退出状态。
每项日志见 logs，逐轮进度见 progress。先核对进程、状态和锁。控制器退出后，在同一环境与持久终端使用以下对应入口。

```bash
python -B -u -m MSTT.run_timee_high703 resume
python -B -u -m MSTT.run_timee_high703 resume --compatible-from "$PREVIOUS_CODE_SHA"
python -B -u -m MSTT.run_timee_high703 resume --audit-only
```

兼容恢复仅限复审后确认对已产出部分无影响的后继提交，传入 state.json 中此前的 code。
同一任务从 last_checkpoint.pt 恢复优化器、调度、RNG 与监控进度。
已有 selection.json 的任务只恢复回放及下游。发布或归档失败仍续接原 run。
兼容接管时 state.json 的 previous_controllers 保存上次控制器命令、PID、心跳、版本和退出原因。
仅补联合评分需四项发布均已登记。身份或校准改变时应隔离旧证据，重新审定最早失效的步骤和测试暴露范围，
不得用兼容标志跳过重封存。

## 封存与原件

检查原 E 主检查点、数据、日历、图、类表与历史身份。预检测试文件只用文件信息和摘要。
验证回放单独归档。四频齐备后先拟合直接 FIX，再验证既有历史先验，读取 c、K、λ 后拟合 FIX-recal。
每次仅用验证高半，完整四日或同步留出一日，按方向绝对值取较低加权中位数。
freeze.json 回读与 opening.json 构成全批测试屏障。测试主结果为 FIX 与 FIX-transfer。
低半保持 E 或修正基准。主副重载和原生终评通过后逐项执行 task_runtime 发布和 CPU2 原位校验。
终评在开放后重新映射训练窗，供四级监控按原清单读取固定训练样本。此时没有训练更新。
真实更新的梯度取自 monitoring/high703，通用监控中的全网探针单独用于诊断。
报告按完整验证系数分别列出验证和测试的端点差、精度项及误差抵消项。

每个实验的 training/seed_42 下保留唯一正式运行。audit 下按 high703_validation 与 high703_replay 独立分代。
跨频原件在 training_results_3s/audits/mstt_timee_high703 下按批次存放，
封存代次含系数、验证曲线及验证先验，联合代次含测试先验、逐块统计和 schema.json，
复核代次含独立重算结果。每项外部回执的 files 为完整清单。

## CPU 复核和仅补交

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -u -m analysis.mstt_timee_high703.tables review
python -B -u -m analysis.mstt_timee_high703.tables draft
python -B -u -m analysis.mstt_timee_high703.tables deliver
python -B -u -m analysis.mstt_timee_high703.tables confirm
```

先 review，再 draft。独立回读按抽样读取预测，按日期和抽样号定位 20 个验证块。
每折排除同一天的五块，同时核对拟合日、留日误差和留日参照。复核失败记录可保存在控制目录的
`review_<时间>.log`，复核通过后随复核代次归档。外部 narratives/draft 保存五份表格草稿。逐份审核原件后，
在 narratives/reviewed 下写入对应 all.md、30min.md、1h.md、2h.md、day.md 的中文研判。
deliver 逐份核对草稿后写入本批报告并合并索引。仅补交复用已核验原件，从草稿或交付步骤继续。
人工逐路径核对差异和大小，单独提交五份报告及本批索引变更，最后执行 confirm 将实际提交绑定到 15 项验收记录。
确认明细见控制目录 delivery.json。禁止自动推送。
