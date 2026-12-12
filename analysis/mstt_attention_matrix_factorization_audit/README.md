# CPU2 时间表征 E 空间注意力审计 r2

本目录实现冻结 `tod_jointhour` E 的空间矩阵审计。r1 停在 discovery 之后，depth 完成收据为零。原报告继续保持 `INCOMPLETE`。本次修订仅实现代码，r2 运行、复用准入、作用域 QC、交换与成本结果均待运行时 QC。交换目前为 `NOT_RUN`。这里没有新模型或训练任务。

## 未来运行与恢复

**下列命令仅供用户以后明确授权时使用。本次不执行。** 在 CPU2 的 `dev/cpu2` 工作树根目录使用当前 Python。需配置仓库四个 TRAFFICFLOW 根目录，保留 Git 中的实施及归档对象、本机原 TMP 和已归档报告。依赖 PyTorch、NumPy、scikit-learn、threadpoolctl、pandas、matplotlib 与支持 OpenMP 的 g++。

首次启动使用

```bash
python -m analysis.mstt_attention_matrix_factorization_audit \
  --run --audit-id cpu2-e-attention-matrix-factorization-20261212-r2 \
  --reuse-from cpu2-e-attention-matrix-factorization-20261212
```

恢复同一审计使用

```bash
python -m analysis.mstt_attention_matrix_factorization_audit \
  --resume --audit-id cpu2-e-attention-matrix-factorization-20261212-r2
```

- 默认 ID 是上述 r2。首次必须指定 r1 来源。恢复从两处一致的 `lineage.json` 读取来源，不再传 `--reuse-from`。旧 ID 禁止作为写入目标。自定义 r2 ID 也必须绑定同一 r1 来源。缺少来源、旧版无来源的 lineage 或冲突收据均会阻塞。
- 可将首次命令中的 `--run` 换为 `--plan`。它创建独立目录和锁，读取 checkpoint、配置、scaler、图、日历、NPZ 元数据和旧证据清单，写 owner、lineage、IDENTITY、RULES、CATALOG、manifests 和 PLAN。不会启动 worker、加载原捕获张量、提取测试样本、拟合或评分。计划后仍需显式启动。PLAN 只列计划，实际分片数取决于验证选择。
- `--status` 只读 TMP 状态。运行或恢复可加 `--through <阶段>` 在阶段边界停为 INCOMPLETE，例如 `--through discovery`。此时只完成该阶段的分片，后续选择需要恢复。进度只统计正在处理的阶段。
- `--report-only` 仅在已有完整证据上核验身份、收据、哈希、张量元数据、交换系数及覆盖，重建统计、图表和报告。不会启动计算分片、求解、重选、覆盖 freeze 或补测成本。缺证据会阻塞。`--allow-incomplete` 只能将报告降为 INCOMPLETE，所有硬检查仍须通过。

### 输出与错误恢复

| 位置 | 内容 |
|---|---|
| `$TRAFFICFLOW_TMP_ROOT/trafficflow/audits/<audit-id>/` | 独占锁、owner、进程启动标识、资源、status、progress、plan、rosters、receipts、tasks、inventory、runtime、large_tables、临时 C++ 库 |
| 本包 `report/cpu2/<audit-id>/` | 输入身份、规则和清单、来源计划与收据、冻结选择、覆盖、QC、轻量表图、REPORT、SUMMARY、BLOCKERS、RUNTIME、ARTIFACT_MANIFEST |
| r1 的同名根及 `stopped/` | 只读原始证据。禁止清理、覆盖或把半成品改成正式收据 |

可用 `--artifact-root` 和 `--report-root` 指定 TMP 与本包 report 下的父目录。同一 ID 必须保持路径绑定。拒绝链接写目标及原目录嵌套。大表可压缩为 CSV.gz，超过压缩上限时由 ARTIFACT_MANIFEST 指向本机 large_tables。逐矩阵明细和所有大张量留在 TMP。保留 r1 约 39.6 GB 及 r2 额外空间。各阶段按缺失矩阵、因子和缓存估算空间并检查余量。

出现 BLOCKED 时先读 `BLOCKERS.md`、TMP 的 `error-*.json`、任务收据及 `REUSE_PLAN.json`。保留原目录和失败尝试。缺文件或损坏时优先恢复相同 SHA256 的原件，排除磁盘和输入问题后使用同一 ID 恢复。任务按独立 attempt 落盘，完成后原子改名并登记哈希，未完成 attempt 不参与选择。I/O 故障最多自动重试两次。数学、身份或 QC 错误直接阻塞。清单、候选、规则、冻结冲突需查明原因，变更协议时另起 ID。不要改写成功标志。完整状态恢复和 `--report-only` 均须核对准入计划、原始文件哈希及两套 r2 收据。旧版将上游登记为 regenerate 或 measured 的收据不能用于验收。

## 旧证据如何进入 r2

`lineage.metadata` 对照 Git 实施提交 `58bf711eb6e9413ca555783b942a1430db174693` 和停点提交 `3403a36a3dafef7e13cb268a3142b39d5c1894e1`。校验原源码、停点清单、归档和本地收据、旧上游链、模型及生产源码、规则迁移、清单和训练范围。首次运行和恢复未完成任务时核验每个完成文件的位置、SHA256、大小、内容结构和覆盖，核对原 x/y 来源。以下数量是 r1 登记的准入对象，实际通过数以未来核验为准。

| 阶段 | 分片 | 通过准入后的行为 |
|---|---:|---|
| identity_qc | 8 | 引用原捕获和数学 QC，补作用域和恢复检查 |
| train_validation_capture | 152 | 引用 456 个原生缓存 |
| bases | 16 | 引用训练均值、UV、PCA、分组、随机对照 |
| spectral_anchors | 16 | 引用完整谱与校准 |
| validation_geometry | 320 | 引用谱与 t11 SVD 因子 |
| train_shared | 80 | 引用矩阵、context 和系数，重评分并修正 zero |
| robust | 8 | 沿用 PCP、NMF 解及迭代记录，重评分 |
| discovery | 16 | 沿用 66 主预算和对照的末步中间量，重评分和重选 |
| depth 及后续 | 0 | 排除旧 .partial 和旧初筛，按新清单计算缺失位置及其后续阶段 |

**前五阶段的 512 个分片必须全部通过准入。** identity_qc 只能引用原始捕获并补 scope_qc，另四阶段只能 reference。任一分片缺失、损坏或核验失败，整个 r2 在调度前进入 BLOCKED。`REUSE_PLAN.json` 的 blocked_tasks 和 `BLOCKERS.md` 列出任务、文件及原因。应核查原始证据和挂载，禁止用新生成的捕获、基底或谱因子替代旧依赖。r1 报告、缓存和收据始终只读。

**仅后三阶段的 104 个分片允许局部重算。** 上游全部通过后，train_shared、robust、discovery 中通过核验的分片走 rescore，沿用矩阵和 context。仅损坏的分片标为 regenerate，在 r2 目录单独重算并登记为 measured。上游阻塞时，即使计划中有下游 regenerate 项也不会执行。

`REUSE_RECEIPTS.json` 与 TMP 收据分别记录原 ID、文件、原版本和消费方哈希。旧文件只经登记的只读视图访问。r2 新行覆盖视图内同名旧行，原文件不变。非 zero 的旧总体 raw/final 四状态 MAE 和 out_proj 相对误差须在 atol 1e-5、rtol 1e-4 内复现。已完成 r1 的核验不需要为补证书另跑 PCP。

`RUNTIME.json` 区分 measured_in_r2、reused_from_r1 和 total_evidence。每个已求解的矩阵只计一次，同一 context 在不同作用域使用的次数另记。逐窗 `rows.json` 保存原始与投影后四状态、分层、回退和作用域。JSONL 与 FP32 文件逐行对应，后者形状为 [矩阵数,1406,4]，依次记录 A 行绝对误差、AV 行绝对误差、AV 行相对误差、余弦。零向量余弦为 NaN。

## 研究契约与修订规则

四个固定 best checkpoint、model seed 42、AllSpC2All、independent_fcd_v1、p5_p15，输入 12 个五分钟片，目标为最后已观测片。训练 240 窗只用采样 seed 42，验证 240 窗和测试 300 窗覆盖 42–46。每日期和采样种子有三个时段。五个采样种子共用模型。采样窗 MAE 不代表官方全窗 MAE。

- `scope_indices` 只接受末步四头、全历史四头、全历史指定头 0–3、指定位置 0–11 四头。zero 在原生 pre-out_proj context 对选中块清零，A、AV 近似误差留空。旧末步 zero 标为 `legacy_mislabeled_all12` 并排除。原生基准和显式恒等分开。QC 核验无偏置、无 gate、未选块、全清零、单头切片及恢复。全历史一次组装并重放原 out_proj、残差、FFN、flatten 和守恒投影，沿用接收者 V。
- `protocol.MIGRATION` 指定规则差异。正式无观测层改为末步 x_raw 中按通道名定位的 speed_observation_count 等于零。计数代表快照记录，不代表独立车辆。另列正值、(0,2]、大于 2 和 inflow 交叉计数。旧 obs_inflow_zero 只做敏感性比较。流量三分位来自训练全量 inflow 均值。raw 和 final 独立计算，兼容字段 strata 指 final。
- 日期内窗口等权，日期相对变化等权，正数表示恶化。总体 inflow 上限 1%，最差日、高流量层、snapshot_zero 各 2%。均值之比与道路分母加权 pooled 另列。必需层有空窗口或日期原生分母小于等于 1e-8 时正式比例不可判定。最差日只从完整日期计算。物理门逐窗同时检查 raw 和 final 的负值、低于观测、守恒变化，延用训练尺度容差。当前投影仅保证守恒等式。
- `selection_decisions.csv` 分列覆盖、数值、求解、概率、秩、精度、物理和全部原因。只有同频、同预算、同全历史作用域的冻结主候选在验证和测试两侧均合格并过精度门才有 accuracy_supported。strict_supported 还要两侧实际非负且行和合格、逐窗物理不恶化、无回退。strict_low_rank_supported 另需有效秩界和结构实现。状态为 ACCURACY_ONLY_PASS、STRICT_SUPPORTED、NOT_SUPPORTED、INCONCLUSIVE、EXPLORATORY 或 CONTROL。四频交集按相同 ID 分别计算。COMPLETE 只表示交付完整。
- NMF 保留 nndsvda、CD、300 次、tol 1e-4 和训练锚点的两个随机初值。所有必需位置均须达到 solver 停止标准且无零行回退。未收敛标记 SOLVER_UNCONVERGED_DIAGNOSTIC，仅留作诊断。缺代表时列 NO_ELIGIBLE_CANDIDATE。长迭代诊断默认关闭。仅在另行授权下，复制默认配置并增加整数 `nmf_diagnostic_max_iter` 大于 300，使用 `--config` 及独立 ID `cpu2-e-attention-matrix-factorization-20261212-r2-cd<次数>`。这会在该独立审计的训练锚点增加 240 次求解，ID 后缀 `~cd<次数>`，不进入筛选。恢复需传相同配置。
- PCP 只作锚点诊断。旧 converged 映射到 primal_feasible_at_tol，原 dual 是迭代变化诊断，最优性为 PRIMAL_ONLY / OPTIMALITY_NOT_VERIFIED。新求解把对偶矩阵缩放至谱范数和逐元素上界内，用实际 L 奇异值与 A−L 构造可行上界。归一化分母取上下界绝对值和 1e-12 的最大值。证书容差 1e-9，相对 gap 不超过 1e-3 才给出充分证据。干预仍使用原始 S。

## 选择、机制与成本

验证 seed 42 在 t11 筛选后按全历史复核，必要时扩展尚未评价的合格预算，再用五个采样 seed 复核。每阶段保留失败原因和未测预算。先保存并回读 `FROZEN_SELECTION.json`，再捕获测试集。固定参照与自动主候选独立去重，包含总秩 8/16/32 的 SV、CE、UV、常数和两个随机基底，8 组单侧与双侧分组及两个同组大小随机对照，还有训练均值、当前及训练列边际、均匀和其他控制。只有独立入选主候选者可确认。CE、UV 的均匀背景占一维。PCA 模式数不限制矩阵秩。clip 后原秩界失效。

同一频率、模型、split、seed 42、头和时间位置内只交换 UV 或 PCA 系数。早峰和平峰取晚峰，晚峰取早峰。跨日取同 split 循环下一日期的同一时段。PCA 常数零系数共用 train_mean_only。缺 donor 或证据不一致即阻塞。`donor_exchanges.csv` 记录双方 UID、缓存哈希、方向、基底和系数哈希。自身相对原生的差与替换相对自身的差分列。另保留单头及 t0/t5 定位。NID、历史流量类别配对留待后续研究。

`legacy_pairing_bytes` 保留 r1 匹配方式，具体 ID 见 freeze。成本表按单头单位置区分动态因子、固定部署、一次使用、固定资产分摊及稠密 A。按每头 135 个评估窗 × 12 位置分摊。UV 计入双侧基底，PCA 计入稠密模式和 12 个均值。稀疏值为 FP32，实际列索引为 int64。进程峰值 RSS 包含工作区、模型与缓存，不能视为单个算子的独占内存。分开报告生成 A、构造近似、稠密和因子 AV、整窗 suffix 及完整前向。所有事后分解都先构造 A，单头耗时不能推出整窗加速。

阶段串行，阶段内 spawn。协调与关键 QC 为 1×1，证据核验至多 24×5，捕获和重评分 12×8，谱、分解和联合干预 8×15，成本 1×15。按实际 affinity 分配互不重叠的 CPU，依据 quota、可用内存和磁盘收缩或阻塞。batch 1，Torch inter-op 1，直接读取窗口，无 DataLoader 子进程或 GPU。
