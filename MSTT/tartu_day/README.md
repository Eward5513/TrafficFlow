# GPU4 · Tartu R8 的一次日级补充测试

仅处理 `variable_day_p5_p15` 的 2023_06_11、2023_06_14。固定来源为数据批次
20261230T1414Z 和模型批次 20261230T1522Z 的 22、23、24 号主权重。
`tartu_day_expected_span_v1` 的独立种子 1290063813 只决定两个目标概率。
沿用采样 42–46 和原训练期 scaler。此入口没有拟合、选轮、验证或仿真阶段。

在 GPU4 的观测建模工作树根核实 CPU2 导出源和读写挂载后，启动和恢复均用同一命令。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261231T1348Z
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE)"
export PYTHONHASHSEED=42 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -B -u -m MSTT.tartu_day
```

`task_runtime.tasks_root()` 下 `tartu_day_expected_span_v1_20261231T1348Z` 保存
plan.json、events.jsonl、schedule.json、逐日扫描、attempts、逐种子完成记录及 receipts。
检查扫描日志的秒数、worker.log 的前向批次和 headroom.jsonl 的进程与余量。
原扫描器每格 71 × 24 字节，0–4 为本轮名单，25–29 为原日级名单，70 为全量。
核对原始快照、旧矩阵和窗口后归档新日矩阵。首片从午夜空网开始，末片保留在途。
模型只读本代的日矩阵，按起点 0–276 切取 12 片。逐点真值指向正式测试日文件。

本机 control 下同名目录保存控制锁、任务锁、dispatch.json 和心跳。
每个单卡进程持有原 UUID 锁。优先空卡。同型号原运行的预留峰值覆盖正式测试，
另为上下文、缓冲、外部增长和余量各留 1、1、2、3 GiB。
只有多次采样进程稳定、显存波动不超过 128 MiB、利用率不高于 35% 的非空卡才考虑共用。
全程最多四卡，本批只有三个模型作业。风险避让按已完成种子接续。
失败时保留原现场并复审，恢复先查进程、启动时刻、锁和事件，禁止并发接管。

公共原件在 CPU2 的 `tartu/training_results/audits/tartu_day_expected_span_v1/20261231T1348Z/products/{observations,report}/all/g01`。
逐模型原件在来源实验的 `audit/tartu_day_expected_span_v1/20261231T1348Z/g01`。
按回执复查旧测试、逐点预测及配对表，撰写并复核 `analysis/tartu/20261231T1348Z/report.md` 后，
用同一环境执行 `python -B -u -m MSTT.tartu_day deliver` 核验五份归档并登记报告。
最终核对 accepted.json、索引和本地提交。该入口不提交或推送。
