# CPU2 TimeE 守恒投影误差分解

本轮是离线只读审计。只用 CPU2 的 exp/mstt-observation-correction 工作树和已激活的 trafficflow 环境。根目录四个 TRAFFICFLOW 路径按本机 Bash 配置，重新导出工作树。仅在用户授权执行后运行。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_conservation_error_cpu2_v1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"
python -B -u -m analysis.mstt_observation_correction.conservation_error.controller --run
```

## 正式运行计划与自审

1. 验收依赖以提交 3c12aea196a2da47f573cf2b25af5ec37529f5a2 为文档锚。先核 GPU1 终稿、归档的 acceptance 与 78 个阶段关系、summary 的四个评分父对象。以各自主轮冻结对象、split 共享键、inference、每模型 qc 和训练归档为准。只使用原始 CPU2 对象相对路径。逐个核对 SHA、主轮、历史、实际监督和采样。旧控制器、训练器、模型、GPU、H 预测和校准均不进入计算。不会自动提交或推送。
2. 计划有 E0、A、B、C、D 各四频。按 30min、1h、2h、day，验证与测试，采样 42–46，日期 2023_04_22 至 25 和 26 至 30，形成 180 个同键任务。每任务依次读五组，共 900 个模型日。每点键再加 target_slot 11–287 与原序道路字符串，组名单列。旧 D128 MAE 与 MSE 另列 180 个双模型日任务，30min 的 P0/P1/P2 另列 45 个任务。P3 与 E0 同一 SHA 和回执，仅复用。已在 CPU2 正式目录查到全部旧 run、两个划分逐采样文件和所需字段。D128 无单文件身份侧车，采用历史 run、主轮、原始元数据、数据和图摘要、键、真值、逐采样评分以及目录双读清单交叉核验。未取得旧回执的内容单列本轮证据。缺件保留现场，先核同键同权重已验收副本。不可确认时不得换权重、反推原始头、补零或启动推理。
3. 每个 NPZ 先验证 ZIP_STORED、局部文件头、NPY 版本、形状、类型和成员边界，才读映射的当前日期。共享 x 只用于流入。五组再与训练主轮发布预测逐点交叉核对。每采样日 389,462 点，主批每组验证 31,156,960、测试 38,946,200。按日核对所有值、日期、日型、槽序、道路、整值真值与守恒。P0 恒等，其余按 FP32 顺序 N1−N0−I+O 和目标 scaler 往返，仅回放 QC 与 Q32 使用此精度。FP64 物理量计算 R、真实 U、理想 Q* 和统计。权重和 1e−6，原生残差及回放 1e−4，FP64 投影 1e−9。几何绝对 1e−9 加 2e−13 倍点能量。总账按日稳定求和，未舍入评分 1e−9，发布训练表 1e−5，展示值半末位。
4. 守恒法、共同流量、共同存量、同步变化按 science.B 的四个行向量，先核正交、重构、平方和、流入符号分摊、二阶矩、原生位移恒等式和单纯形闭包容量。收益取前减后，模型差取候选减参考。P0 的平面修正没有 MLP 含义。能量份额按总平方和作比并列频率等权比。零分母与空层为 null。固定 E0 两套独立掩码，对账全量。E0 小残差例与反例在 |r|≤0.01 且两项流量误差同号或异号内最大化两项绝对误差的较小者，平局按上述频率、采样、日期、槽和道路原序取首。验证和测试分开，不用真值选参。
5. 入口先限制底层线程池。控制器持有独占锁，fork 子进程继承锁。读取和归档限流，首批四个正式任务估计 RSS 和吞吐。按可用核、外部负载、内存与 I/O 压力动态补位，计算上限 120，至多八个分片同时写。检查 WORK 下 state.json、attempts 各代次的 events、resources、workers、failure、exit、jobs 和 version。上次进程全部退出后重复原命令。输入与科学代码签名相同且每个文件摘要和键均匹配才跳过已完成分片。异常先保全并修复，汇总、原件核验和审核交付可分别恢复。
6. 单模型 45 个日期的原件在该实验 audit/mstt_observation_correction 下。coefficients.npy 按 R 四向、U 四向的行序，列按槽和道路。points.npz 保存 FP32 Q32，平面三向 t，RQ、QU、RU 的逐点收益（流入绝对、四态绝对均值、流入平方、四态平方均值），主批另含 E0 分层，E0 另含真值理论界。statistics.json 保存未舍入充分统计、例子及最大偏差键。跨实验原件按正式 audits 路径分别封存输入、各频、整体和终稿。summary.json 中 sums 是加总量，mean 是除全量点数后的值，derived 包括协方差、比例和条件均值。tails 是合并后精确分位，reconciliation 保存逐项对账。各代均有独立 registry 回执。

## 终稿

科学验收后在 WORK/review.md 写入人工复核的中文综合结论，含批次号。以下命令重新回读单实验与联合清单，发布五份 Markdown 和本批索引。只在精确暂存并本地提交后运行最后一条。验收结果保存在 WORK/delivery.json。

```bash
python -B -u -m analysis.mstt_observation_correction.conservation_error.controller --review "$WORK/review.md"
python -B -u -m analysis.mstt_observation_correction.conservation_error.controller --confirm "$(git rev-parse HEAD)"
```

## 精确抵消复核

首轮评分对账通过后，检查 30min 测试采样 42 首日发现矩阵点积可能把严格抵消算成极小非零值。保留旧代次和回执。流量、存量先求和再除以 √2，平面方向用 bᵀt = bᵀ(p−z) 计算，并逐点对照去法向位移。严格零按新结果直接判断，未设阈值。用实际两端系数的平方差和过冲分类独立检查每个方向。重复 --run 保留来源，按新签名重建共用该运算的全部分解和汇总。coordinate_review 记录对旧版的逐日差异，R、Q32、U 的原始指标逐日要求不变。新 RQ、QU、RU 各十行，前四行顺序不变，后六行依次为 O、N0、N1 的绝对误差收益和这三项的平方误差收益。
