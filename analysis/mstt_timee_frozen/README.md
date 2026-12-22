# GPU1 冻结 TimeE 后的专属专家

仅在已核实的 GPU1 工作树、项目 Python 环境、CPU2 NFS 输出根启动。
使用本机配置的 DATA、TMP 和 OUTPUT 根。若 CPU2 导出用 IP 地址，
先比对本机挂载配置和实际 findmnt 源，将确认过的完整导出源赋给
`TRAFFICFLOW_CPU2_MOUNT_SOURCE`，`TRAFFICFLOW_CPU2_OUTPUT_ROOT` 与输出根同址。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
unset MSTT_AFR_DIRECT TRAFFICFLOW_RESULT_REL
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -u -m MSTT.run_timee_frozen start
```

使用持久终端，查询用 `status`，控制器中断后用 `resume`。
兼容修复须审查差异并提交，再给 resume 传 `--compatible-from <原执行SHA>`。
核验计划、数据、分支、父权重和阶段依赖后才能接续。控制根为
`$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_frozen_specialists_v1`。
state.json 锁定任务、SHA、进程和设备，logs、progress、inputs、receipts 分别保存尝试日志、
实时进度、输入证明和回执。batch.lock 限制单控制器。四个进程继承槽锁和全机 UUID 锁，
每个 GPU worker 只持一张空卡。CPU 工作隐藏 CUDA。内存准入为每个拟合进程 110 GiB，
缓存只存本次进程一个频率的空间残差，门控阶段原位换为归一化特征，结束即释放。
暂存预留 220 GiB，正式盘预留 180 GiB。发布后保留暂存用于独立复算。

A 全路、B 两半、C 四类，训练日固定分组。每阶段 100 轮，训练 16、评估 32，
FP32，优化器和调度沿用 E。每个主键只有一个正式 run，expert 和 gate 各存主副最佳、
最后一轮、监控和预测。阶段内轮次从 1 开始。恢复检查点原子包含两条最优轨迹、模型、
优化器、调度、历史和全部 RNG。监控矩阵三列为每步 J、裁剪前梯度范数和 I。
每轮验证保留五抽样 I、J 及投影前后四通道。按 I、J 各取最早最小轮。
同轮次主副预测复用 I 文件。预测 pair 的末两轴为 [final,raw] × 四通道，均为车辆数。
gate 权重标量在两组物理预测上共享。重新评估由冻结实验入口严格重载，检查 E 的正式
预测、分支回填、梯度与守恒。独立迁移矩阵和计时只在审计内使用。

若整网一次性扩展单支改变 FP32 矩阵乘法形状，迁移回放按训练期分组逐块运行每一支，
用独立类别索引直接写回 1,406 路，再逐支投影和抽取责任路。部署与训练仍按原路径执行。
回放与部署的逐点核对阈值保持 2e−4。已通过核验的早期整网诊断按版本保留。
拒收的诊断在 assigned_replay 下的 rejected/尝试号 保留原分片与同批输入复现记录，
不进入候选、系数或正式评分。重启沿用已验收的专家、门控、静态训练期权重与实测计时。

CPU 校准仅用验证，按日留一和完整验证分别解加权绝对误差。调用旧一维中位数内核，
独立验证次梯度和端点。直接融合、原系数迁移、冻结卡尔曼后重新校准三组均保留未截断
及同系数流入下界。历史先验仅在两个阶段选模完成后读取。freeze.json 封存全部身份和
系数，opening.json 记录回读哈希及测试开放时刻。下界和卡尔曼不改动其他通道。
日分片按 split、seed、date 查找，slot 与 network.npz 中的字符串道路轴构成完整键。
按实验保存 assigned_replay，跨实验指标与历史分片保存在联合审计
`audits/mstt_timee_frozen/<批次>/products/report/all/<代次>`。schema.json 说明数组和重建式。
归档用 task_runtime 及 experiment_archive，执行中逐段登记 experiment_index。
报告经复核后单独本地提交，只纳入本批 Markdown 与索引。无自动推送或旧队列入口。

## CPU2 回读与本地报告

队列达到 verified 后，在同一工作树和根路径下隐藏 CUDA，运行以下入口。
review 重新核对 25 份 CPU2 回执、主副检查点、窗口顺序、配对块及完整和留日解。
draft 将表格写至控制目录的 narratives/draft。复核表格并在 narratives/reviewed
以 all.md、30min.md、1h.md、2h.md、day.md 撰写各篇结论。deliver 核对草案未变，
插入结论并以文件锁更新正文和本批索引。三步都不提交，交付仅暂存本批 Markdown。

```bash
export CUDA_VISIBLE_DEVICES=""
python -B -u -m analysis.mstt_timee_frozen.tables review
python -B -u -m analysis.mstt_timee_frozen.tables draft
# 完成五篇结论复核后
python -B -u -m analysis.mstt_timee_frozen.tables deliver
```

复核以联合归档为输入。独立发布检查、完整控制器终态和未随上一代次封存的控制日志
单独归档为同批次的 `<UTC>_<复核版本>_review` 代次，清单指向来源及其回执。
原始训练、分片和联合表不再复制。主结果用 receipts/joint.json 定位，
复核用 receipts/acceptance.json 定位。复核归档失败可重入 review 只续交已有证明。

训练行的后续审计状态存入本批索引控制记录，与 Markdown 保持一致。
单独手动提交五份报告和本批索引后，在交付提交仍是 HEAD 时运行
`python -B -u -m analysis.mstt_timee_frozen.tables confirm`。它核对实际提交文件范围，
重新验收 26 行关联的 CPU2 回执与 Markdown，记录外部 delivery.json，不自动提交或推送。
