# MSTT 观测模型

本系列使用 `exp/mstt-observation-model` 分支。两个入口各用独立 ID、回执和交付路径。

| 研究 | 模块入口 | 正式报告 |
|---|---|---|
| [局部有效渗透率与车辆抽样噪声](local_penetration/README.md) | `python -B -m analysis.mstt_observation_model.local_penetration` | `report/cpu2/<audit_id>/REPORT.md` |
| [历史预测 Q 与 Û](../../MSTT/configs/observation_model/matrix.json) | `python -B -u -m MSTT.run_observation_model` | [GPU4 报告](report/gpu4/timee_obs_model_gpu4_v1/REPORT.md) |

## GPU4 训练和恢复

在 GPU4 的该工作树内使用已配置的 trafficflow 环境。首次执行须有正式授权。
预检绑定旧矫正提交中逐点数据的 SHA-256、CPU2 的主权重、训练数据和选轮规则。
训练只读取同频数据，目标标度取 20 个训练日采样 42 末槽车辆数的总体均值与标准差。
按日确认重叠窗口完全一致后将 288 槽保存在内存中，切取原始 12 槽。保留完整身份，
状态 MLP 和辅助门控只读前 11 槽。两项任务都以本目标车辆数 MAE 优化及选轮。
主权重和副权重分别依照五采样验证流入 MAE 和目标损失，平分取早。
验证与测试的各采样分别重建 X 和 U，检查 Y 和坐标一致。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
B=timee_obs_model_gpu4_v1
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_model/$B"
RUN=(python -B -u -m MSTT.run_observation_model)
"${RUN[@]}" --stage preflight
"${RUN[@]}" --resume >>"$OPS/controller.log" 2>&1
```

首次不带参数执行也会先预检。后续复用清单时加 `--resume`。父进程持本机控制器锁，
子进程继承任务锁和所需的共享 GPU UUID 锁。只在 CPU2 挂载可写时执行，暂存放在
`$TRAFFICFLOW_OUTPUT_ROOT/.trafficflow-scratch/$B`。完成后由 task_runtime 发布，
保留 last 和暂存，按相对路径、字节数及 SHA-256 核对完整目录。

```bash
"${RUN[@]}" --stage status
tail -n 20 "$OPS/controller.log"
tail -n 4 "$OPS"/attempts/*/*/*/worker.log
```

`status.json` 每轮记录心跳、进程和待执行阶段。失败时先读 attempts 下的 failure.json、
exit.json 和 worker.log。控制器继续其余依赖已满足的任务。修复后用原批次 `--resume`
接管存活进程，未完成训练从 committed last 续跑，首轮中断且无 last 时隔离现场。
已训练任务只补发布和归档。审计和汇总按源码指纹与上游回执重建。训练指纹变动须先检查
兼容性。不要清空原批次或替换正式目录。

## 审计和验收

各频的两项归档齐备后，逐采样严格重放主权重，验证末槽干预和历史响应。
核对旧审计 A、E 及 q 的指标。q=X−e×σX，其中 σX 为该频输入流入标准差。
只在验证集计算非负 K，用 |X−S| 加权的 (Y−A)/(X−S) 下中位数，忽略零新息，
全零时取零。直接修正 A+K(X−S) 和固定融合 T+(X+M−T)/3 分表计算。
保留原始负值和所有零样本。明细按频率、split、日期、采样切块，内含槽号和字符串道路 ID。

汇总阶段复核八份完整归档，再根据交付明细独立回算各频和四频主表、配对差及 K 最优性。
预期 180 块，验证 31,156,960 点，测试 38,946,200 点。只有 status.json 中 accepted 为真且
remaining、active、waiting、failed 为空才完成。按原有计算粒度保留逐块 NPZ。CPU2 逐文件验收 manifest.json 和独立重放结果。
历史输入按矩阵记录的观测修正分支旧提交、批次和路径查询本分支清理库。
工作树只更新报告和实验索引。程序不自动提交或推送。

### 启动前自审

1. 沿数据、屏蔽、损失、主副权重、完整监控、归档、历史来源和报告检查。
   修正独立复算主表行数，按每采样 3 个 X、4 个 U 和 16 个 Y 方法核对。
   补充对采样标准差、配对差与等权汇总的独立校验。
2. 复查以上路径和依赖队列。补充报告中 X 分层与历史响应实测表，保留逐块明细。
3. 复核清单、种子、尺度、增益锁定、日期口径、阶段回执、继承锁、续训、重放和交付。
   源码审查无待修项。设备与实测验收另见本批预检、运行和验收记录。

## TimeE 四态联合投影单次实验

`timee_mse_obsbounds_gpu4_v1` 只训练 `timee_mse_obsbounds_gpu4_v1_30min`，
模型种子与训练采样均为 42。入口从同一工作树读取 TimeE 母配置，
核对展开配置仅变更身份、`loss=mse_raw`、`joint_obs_lower_bound=true`。
目标为末片四通道实际车辆数，观测取同一路末片前四个原始输入。
训练 100 轮，按验证 42–46 等权流入 MAE 和总目标分别保留最早最优权重。
正式批次首步探针在第 1、5、10、25、50、75、100 轮直接读取求解器的选择和同一计算图的梯度。
逐轮全量记录与抽样 NPZ 在训练结果的 `monitoring/bounds/`。

在 GPU4 的已授权工作树设置 `TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"` 并导出。
此批次的唯一恢复命令为 `python -B -u -m MSTT.run_timee_bounds --resume`。
控制目录位于正式结果树的 `operations/mstt_observation_model/timee_mse_obsbounds_gpu4_v1/`。
只使用已有 `plan.json` 的物理 3 UUID 和已核验的 CPU2 挂载。窗口映射、缓存与临时结果均置于
`task_runtime.task_dir(run_id)`，批次、作业及物理卡锁保留在本机控制目录。
13 次约 5 秒间隔观测须满足均值低于 30%、P90 低于 60%、无新增 PID，
可用显存至少 8,704 MiB 加各进程显存波动量。锁内复核后，单个训练子进程继承锁和 UUID。
控制器观察共卡压力，必要时保留最后已提交轮再排队。首次真实退出后仍只允许物理 3。

先核对 `active.json`、`status.json`、`phase.json`、`attempts/` 和 `receipts/`。
控制器按已验收阶段接管，校验活进程、父阶段、代码和数据版本，避免重复派发。
训练通过 `task_runtime.publish_result` 发布并单独验收。冻结回放、统计和报告均在 CPU 上执行，
共同归档于 `audits/mstt_observation_model/timee_mse_obsbounds_gpu4_v1/products/report/all/`。
沿用历史 E0 与 H 的同键预测，R、E、N、J、Q、QJ 使用各自同一头部，
卡尔曼 F 迁移旧系数，V 在验证全集封存。逐采样、逐日、分层、物理与反例见统计代次。
仅交付本批次的中文报告和实验索引行，程序不提交或推送。

复审时对未提交且摘要一致的初稿使用一次 `python -B -u -m MSTT.run_timee_bounds --resume --revise-report`。
此模式要求前五阶段的回执齐备。核验上游后仅派发 CPU 报告任务，保留初稿归档、
原索引记录以及控制目录 `draft/` 下的初稿与回执。正式报告代次另存训练标签
与上游 CSV 的逐格核对记录及非守恒键（`training_source.json`）、QJ 浮点舍入明细
（`qj_roundoff.csv`）、分日期和采样的位移与共同低估计数（`stability.csv`）。
随后按普通 `--resume` 核对有效代次，保留报告生成时的代码版本和时间。
