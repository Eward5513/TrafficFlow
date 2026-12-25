# High703 和 R2 固定后的双路增量审计

在 CPU2 的 exp/mstt-observation-correction 根目录使用本机 TrafficFlow 环境。只做已授权的离线复算。入口不会执行训练、模型前向、拟合、搜索、GPU 操作、旧控制器、提交或推送。

~~~bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_high703_r2_dual_kalman_ac_cpu2_v1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"
RUN=(python -B -u -m analysis.mstt_observation_correction.high703_r2_ac.controller)
"${RUN[@]}" --run
~~~

## 依据与计算顺序

* 配置见本目录 __init__.py。按两支固定提交和实验索引定位各代 verified.json。复验[四状态底表](../report/cpu2/timee_kalman_io_bounds_cpu2_v1/review_45c5b950b1264276dc3e0164/REPORT.md)、[裸模型审计](../report/cpu2/timee_dual_kalman_fusion_cpu2_v1/review_c710c15ffaaa8fef984461ff/REPORT.md)、功能路由的 AS、Flow12 和 Coop5 原点。只从 Git 对象取功能路由源码和报告。训练目录按既有新旧路径核对，汇总和报告共用同一份 CPU2 原件。
* 按回执复验主轮、历史末片隔离、5 个采样、日期槽位、路序、日历、窗口与物理量。按采样存放的 NPZ 使用只读映射。U 为正式 T，主计算 T 采用 AS 锚点的 E，S 采用从头训练的 High703 主轮，按 final 轴。H 读四态原始先验。只用已锁的前 20 个训练日统计。主锁取 AS freeze 的 c、K、λ、aH、b0、b1，核历史版本、训练采样 42 和道路分组。裸模型 α、β、增量和摘要只作旁证。
* 高半 EQ 取 0.5，FIX 逐频取 full.aH。低半仅用 T。P 先融合四态，再从两个流量分别算 λ(H+K(X−(1−c)H)−P)。old 只加流入，A 同步加流入增量，C 同步加两路平均增量。低半原始流入观测为零时仅将自身 Q 的流入乘以对应保留比例，得到 R。Z 用四态观测下界和抬升新增残差补偿。FP64 恒等式、收益容差 1e−9，AS 原恒等式 1e−10，投影预测跨源 2e−4，原生守恒 1e−3，另外统计超过 1e−4 的比例。历史分块取 R2K 与高半 D0K，保留两半实际点数。Coop5 仅读第 0 轮相应列。
* 每频验证 20、测试 25 日块，每块 389,462 点。每块 8 主输出。先锁定来源与协议，完成全部验证和回读，汇总验收后另存开锁凭据，再开放测试。流入收益 A 减 C，日内平均五采样、再平均日期和周期。按原始误差合并分位数，频内 MSE 开方后等频。分层按半区、道路类、触发、实际改变、观测组合、真值、增量差符号和幅度、流量权衡。单片残差和同日同路相邻槽差分别计量。极值并列按频率、种子、日期、槽、原道路序取首。

## 监控与恢复

在持久会话执行。控制器独占 WORK/controller.lock，fork 子进程持锁至退出。单线程数值库，最多 120 个工作进程，首四个正式块测算内存。按亲和性、cgroup、余量、负载与 I/O 调节并发，最多 40 读、12 写、4 路归档。查看 WORK/state.json 的 PID、创建时刻和心跳，核对 attempts 下各次 version.json、jobs.json、workers.jsonl、resources.jsonl、events.jsonl、错误及退出。中断先确认进程身份与锁释放，再执行原命令。保留失败尝试。按来源、计算与阶段依赖签名复用有效分片，复验内容和回执。归约变化只重做受影响的汇总与依赖它的步骤。报告与最终交付独立恢复。

原件在 CPU2 输出根的 xuancheng26/training_results_3s/audits/mstt_observation_correction/本批号/products/report/all。reuse 存 inputs 与 freeze。points 代按划分、采样、日期定位日块。points.npz 存 P、Q、R、Z、两增量、触发、比例、真值和主配对流入收益。索引除以 1406 的商加 11 为槽，余数查 inputs.json 中该频 edges。原始四态由 days 及模型回执定位。下界抬升、补偿与配对误差由这些值无损恢复，逐日核摘要。statistics.json 保存逐层统计、案例及校验。proof.json 记录全部独立回读。summary 保留各面板、贡献与精确分位数。各代在原位逐文件核路径、大小、SHA-256。索引和五份中文报告由 [交付机制](../../EXPERIMENT_DELIVERY.md) 写入本工作树。

## 审读和确认

先查 WORK/science.json 与所有回执。在 WORK/review.md 填写按实际结果撰写的中文首段答案、单独一行三连字符和含批次号的讨论。运行审读入口后逐份检查报告和索引，单独本地提交这五份报告和本批索引，再确认提交、链接、归档和最终 WORK/delivery.json。

~~~bash
"${RUN[@]}" --review "$WORK/review.md"
# 完成人工审读和本地交付提交后
"${RUN[@]}" --confirm "$(git rev-parse HEAD)"
~~~
