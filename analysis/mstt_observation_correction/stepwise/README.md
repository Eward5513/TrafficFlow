# GPU2 宣城 TimeE 逐步消融

仅用于获授权的 `exp/mstt-observation-correction`。以
[TimeE 父配置](../../../MSTT/configs/time_decomposition/tod_jointhour.json) 为准，
[本批矩阵](../../../MSTT/configs/observation_correction/stepwise.json) 固定 A–D 的任务、编码、实验号和 E 的原件身份。
`30min`、`1h`、`2h`、`day` 均用各自的 `variable_<freq>_p5_p15`。
A 是 1→1，B 是 4→1，C 是 4→4，D 是 6→4。仅 D、E 有辅助门控，仅 E 有动态投影和双项训练目标。
新训练保留完整监控、主副权重和末轮。五个验证采样等权，平局取早。
A 沿用 I2I 的单目标选轮，两份文件同轮，验证损失用同一物理 MAE 归约。
B–D 主轮按流入，副轮按训练目标。验证重载并记录主轮身份后才终评。

## 正式运行

在 GPU2 已配置的 trafficflow 环境和本工作树根核对四根、Git 身份、可见设备、当前进程、
共享锁、实际 NFS 来源和 CPU2 余量。仅在已确认输出根就是 CPU2 正式挂载时执行下列命令。
保留主机已有的设备授权。若控制器中断，先核对状态和进程，按原批接管。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_stepwise_gpu2_v1
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_CPU2_OUTPUT_ROOT" -o SOURCE)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_correction/$TRAFFICFLOW_BATCH_ID"
CONTROL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/$TRAFFICFLOW_BATCH_ID"
python -B -u -m MSTT.run_stepwise --detach
```

`batch.json`、`controllers/`、`inputs/`、`attempts/`、`dispatch.jsonl`、`controller.log` 和
`receipts/` 在 OPS 中。CONTROL 保存本地调度锁、活动作业和心跳。
用 `cat "$CONTROL/status.json"` 及 `tail "$OPS/controller.log"` 对照当前进程、轮次和回执。
首次取得空卡后始终只用这一 UUID。每次启动都重新排他取锁，核对无外部计算进程、系统桌面以外的进程、
利用率为零、占用低于 1024 MiB 且可用至少 12000 MiB。子进程继承作业槽与 UUID 锁。
若需暂停后续派发，在 CONTROL 创建 STOP 文件，恢复前保留并移走该标记。
原控制器退出后使用同一环境执行下列命令。

```bash
python -B -u -m MSTT.run_stepwise --resume --detach
```

检查存活进程与继承锁后才可接续。以末轮已提交检查点、训练验收和发布状态分别判定待办。
已发布结果原位核验，已完成暂存仅补发布，不为交付重训。生产调度不执行 Git 提交或推送。

## 审计

按原始道路、真实日期、划分内窗号、目标槽、采样配对，用训练归档中的
`predictions/seed_<id>/{validation,test}.npz` 与身份文件核对 `pred_raw` 和全量真值。
每频封存一次对照。均值、样本标准差和配对差均用未舍入值，四频先同号平均。
训练和审计回执分别由 CPU2 的 registry 保存。联合原件位于
`xuancheng26/training_results_3s/audits/mstt_observation_correction/timee_stepwise_gpu2_v1/products/report/all/`。
按[实验索引](../../EXPERIMENT_INDEX.md)定位各代次。最后复核分频、汇总、并发证据与清单后，只提交审核过的中文 Markdown 和本批索引行。

分频及汇总行按实际来源分列 A–D 新训数、E 只读复用数和缺失频率。完整训练路径及回执见对应
`verified.json` 的 `identity.runs`。若仅需修正索引说明，核对既有交付记录与封存回执后，
用 `stepwise.audit.index_audit` 更新同一记录，保留原评分代次、代码版本和报告。
