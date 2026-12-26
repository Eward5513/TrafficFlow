# MSTT implementation reference

This file is not normative and not required reading. The code and
[AGENTS.md](AGENTS.md) win when they disagree. Read a section only when the
current task touches that implementation. Nothing here authorizes training,
an audit, a smoke run, or a change to the Temporal Mix E research baseline.

The parent JSON `configs/time_decomposition/tod_jointhour.json` still stores
an absolute `output_root`. `MSTT/train.py` rewrites `output_root` from
`data_root.output_root()` before publication. Do not copy that absolute path
into new configs.

## 正式重建方法

使用 [README.md](README.md) 中的统一命令。移植依据为 main
`8798d7f63f4ed349d038c60d5e77c6e12e4ea9a2` 的 Temporal Mix E、
exp/mstt-functional-routing 的 `6668a231e80d0ec80facbe4654c8bf4b17f83da9`
和 exp/mstt-observation-correction 的 `f6deee2120b9e4b642f4d03837199b8b6433bf9c`。
旧报告的 A 或 H 可能指历史先验，S 可能指高半。以运行身份认定。配置
[reconstruction_history.json](configs/reconstruction_history.json) 固定四频各四角色的地址、主权重和 CPU2 回执摘要。
自定义来源可按频率提供 sha256、receipt_sha256。任何复用都要核对归档原件并重新生成验证预测。

| 阶段 | 实现及证据 |
|---|---|
| 计划 | reconstruct.parser、protocol.build_plan 解析条件、角色和规范路径。计划、源码签名与主机根保存在控制目录。 |
| 准备 | data.prepare 核对 manifest、日程、day_identity、训练统计、图、额外输入和目标尺度。预开放只对测试原件做元信息及字节摘要检查。 |
| 训练 | roles.configuration 和 trainer.train_task 各自重置 seed，记录初始化参数、逐轮顺序、验证面板。protocol.supervised 在全路 forward 之后裁两项监督。 |
| 权重 | roles.qualify 从受信原件逐项复算最早主副轮。只读取独立配置、训练历史、初始化、选轮、验证及权重文件。H 用 high703，L 用 flow_specialist，R 用 prior 与零缓冲。 |
| 推理 | bundle.snapshots 仅保留主轮状态字典。Method._restore 从图和数值 scaler 构造网络，比较键、形状、dtype、scaler，严格加载并冻结。Method.predict 和 model.reconstruction.reconstruct 共同服务验证、测试及部署。 |
| 标定 | panels.calibrate 只连接验证分块和训练总和。calibration.parameters 根据训练总量和求解记录还原参数。manifest.json 最后写入，缺失时无法加载部署包。 |
| 开放 | workflow.Controller.before_test 重新核对原输入和角色、封存包、基础与回放分块、R 隔离、标定、真值与验证回执。metrics.replay_selection 复核流入 MAE、目标损失和计数。整批通过后才归档并写开放记录。 |
| 终评 | 原生 trainer.finalize_run 使用 run_contract、prediction_archive、monitoring.replay_level4，通过原生验收后立即调用 task_runtime.publish_result。测试 Q 由封存包重算。metrics.score 在预测之后取标签。 |
| 交付 | delivery.freeze 逐件验收联合封存与验证。delivery.conclude 用 experiment_delivery.deliver 交付测试原件和 Markdown。可按批次状态继续。 |

每角色的模型构造信息见角色 JSON 的 spec，已核对的父配置和数据字段见 resolved。
复用预检和封存包都调用 bundle.restore_model。预检严格加载已有的主、副权重，
同轮时逐张量比对。对旧记录，config.model_config_from_saved 只补明确定义的
LEGACY_DEFAULTS。原 T/H/L 缺少 observation_mode 时为 full。R 必须明确为 prior。
适配器记录字段补齐，保持原权重名，拒绝非原生投影、启用路由、错误初值来源、错误责任路或不匹配的文件。
旧版合法的惰性字段由 config.reject_retired_config 与模型身份比较限制。主副都记录零基索引与一基轮号。
副轮缺失不影响历史推理，已发布和历史目录从不就地续训。当前批次训练保留最后轮及两赢家。

正式训练按 pending、last、`committed_epoch.json`、主副赢家的顺序提交，再写历史与日志。
checkpoints.resume_checkpoint 只读取训练材料，可识别 last 比回执先提交一轮的中断。
有已提交证据时必须有有效 last。selection.json 锁定初始化、配置、全部轮次、恢复材料和双赢家。
终评与发布重验这些文件，roles.verify_published 用只读复用流程核实 CPU2 归档。
历史 T/R 缺少可信逐采样记录时，回执和报告标记 mean_only。H/L 的选轮和全网诊断分开列示。

直接融合分别记录是否有非零方向、最优区间、唯一性与下端点规则。K 记录零方向及共线性。
目标间隙仅证明目标值精度，K 的唯一性未判定时为 null。每个评分面板单独生成 `targets.json`，
将日块的日期、采样、槽位、序号、道路顺序、来源和真值摘要绑定到评分回执。
bundle.inference_id 用模型、时间表、预处理和推理源码的相对文件名与内容计算摘要，
在封存、开放、独立加载、预测与评分时沿用。storage.check 分文件系统估算剩余写入量，
按启用角色、变体及实际数据类型计算数组字节，扣除已完成项并为监控、归档和临时写入预留空间。

训练的正式位置保持为
`xuancheng26/training_results_3s/datasets/<dataset_id>/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/<observation_key>/<experiment_id>/training/seed_<model_seed>/<run_id>/`。
legacy 去掉 training 段。批次和角色名共同确定新 run_id。CPU2 联合目录的 manifest、opening、
每个分块 sidecar 和验收回执串联到原始 run。单个分块中的四态 raw/final、两路 delta、P、Q、
单路同步结果与显式请求的变体使用同一日期、槽、采样和道路索引。评分目标单独保存。
训练与验证用不同统计域，输入标准化采用原 FP32 运算，投影回物理尺度后融合用 FP64。

## 清理与兼容边界

- 保留原生 train、evaluate、finish_run、run_experiments、共享图和守恒、时间表、正式日历、训练统计、
  道路类表、更新监控、分块窗口、预测归档、训练契约。另保留独立一步预测
  run_ad32_forecast_h1 和两份配置，历史 128 维父配置和单模型对照。
- 移除身份预训练和协同续训、零尾、道路时段表、双 TSF、容量扫描、专用输入归一化试验、
  旧门控/联合投影和分组路由试验入口与专用配置。移除无调用的分支输出表。原始统计输入、
  旧路由和投影的加载及诊断由单模型兼容路径使用，不作为新方法的选择项。
- analysis/mstt_id_joint_audit 读取 staged_identity 的谱系字段，mstt_id_pretrain 读取
  identity_runtime.centered_spectrum。mstt_time_decomposition 读取 run_time_decomposition 分组、
  queue_logic 和 tod_daytype 父配置。adaptive_capacity 仅供旧审计及现有测试构造历史配置和队列描述。
  monitor_ffn_capacity、monitor_io_joint、monitor_road_experts 和 model/road_experts 仍被旧审计引用。
  这些历史名称不表示仍提供相应训练队列。旧审计文档中提及的已退役命令适用于其原提交。

## Historical index

These are not the default control, and several cannot be trained or loaded
from the current tree. Metrics and run ids that were copied out are in
[TRAINING_RESULTS.md](TRAINING_RESULTS.md). Do not put removed modules back
in order to reload an old checkpoint.

- Retired as training paths: four independent TSFs, the shared-TSF MLP head,
  history fusion, temporal auxiliary losses, and the other finished branches
  named in `TRAINING_RESULTS.md`.
- The road-width-4 full-context independent TSF stopped on 2026-11-16 at
  epochs 63, 40, 38, and 28, with no test metrics and no queued continuation.
- Adaptive widths 0, 8, and 16 on `p5_p15` finished; the result directories
  were removed from the data disk on 2026-12-08 after the metrics were copied.
- The former `MSTT/run_ad32_p5_p35.py` and `analysis/mstt_ad32_p5_p35/` record the
  Adaptive32 D configuration on `p5_p35`. The four runs are finished.
- Adaptive0 pretraining (`run_temporal_mix_e_adaptive0.py`) and Stage 2
  ST24/PE8 training (`run_temporal_mix_e_stage2.py`) are not in this checkout.
  Do not describe them as entry points here. Their reports, where committed,
  stay under `analysis/mstt_temporal_mix_e_adaptive0_nid_audit/` and
  `analysis/mstt_temporal_mix_e_stage2_audit/`.

Historical record, not verified as currently trainable from this file alone:
per-scheduler CPU and GPU concurrency, memory floors, and host mount notes that
used to live in `MSTT/AGENTS.md`. Use the launcher that belongs to the task,
and the root path rules, instead of those old numbers.
