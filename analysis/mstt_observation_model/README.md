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
