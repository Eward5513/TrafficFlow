# 完整双路方法加入独立 Low703 的 CPU2 配对审计

在 exp/mstt-observation-correction 根目录使用 CPU2 的 TrafficFlow 环境。只有取得本批执行授权后才运行。
控制器不训练、不做模型前向、不拟合、不搜索、不访问 GPU，也不提交或推送。

~~~bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_high703_low703_dual_kalman_cpu2_v1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"
RUN=(python -B -u -m analysis.mstt_observation_correction.low703_dual.controller)
"${RUN[@]}" --run
~~~

## 输入、顺序与验收

1. 从[两专家终稿](../report/cpu2/timee_high703_r2_dual_kalman_ac_cpu2_v1/review_d40208b716a8d3b40f85df98/REPORT.md)对应的 delivery 和 acceptance 回溯 reuse。按两支固定版本、索引与原位回执核训练主轮、预测、封存和日块。功能路由只读 Git 对象与 CPU2 归档。高半从父批锁读取，低半从 Flow12 的 fits[f].I.L.full.t 读取。先封存来源和协议。80 个验证块全部回读并通过五份汇总后才打开测试，100 个测试块只记分。
2. 每频 45 个日块，按采样 42–46 和日期定位。槽 11–287 在外，字符串道路 ID 在内。四态为 I、O、N0、N1。T 和独立 L 取锚点的 E、L 投影轴，独立 S 与 F 逐点核验，H 为单独的前 11 片先验。低半只含 C0、C1。高半两个配置一致，低半在 T 和 T+w(L−T) 间配对。EQ 为 0.5，FIX 分半取验证权重。每套 P 重新算两项有符号增量。A 用流入量同步，C 用两路均值同步。低半 X_I=0 时仅流入乘一次 r，再用 X4 补偿本次抬升新增的残差。所有运算用 FP64。
3. 同实现恒等式容差 1e−10，高半七阶段四量逐点相等。原生投影守恒 1e−3，跨源预测 2e−4、指标 2e−5，另核对历史显示末位。独立按仿射式、布尔掩码和分支下界复算。流入收益为两专家减三专家，按采样、日、频率依次平均。三专家低半允许策略间不同。逐块、同步块、删日、删频和各层贡献均保留。

## 原件与恢复

联合代次位于 CPU2 正式结果根的 audits/mstt_observation_correction/本批号/products/report/all 下。
reuse/inputs.json 包含 models、replays、days、ac、parents 和锁。points 代的 划分/采样/日期/points.npz
保留三专家两策略七阶段四态和两项增量，另存每策略 RC 与 ZC 的逐点流入误差差值。
两专家用 ac.points[划分][频率] 下同键的不可变 points.npz 及其 r，核全部原值。
按列号除 1406，商加 11 得槽，余数查 frequencies[频率].edges。
statistics.json 绑定来源、两端与四态配对摘要、分层及极值。proof.json 为独立回读记录。
每个阶段用 experiment_archive 验路径、字节、SHA-256 并原位归档，按实验索引定位。

WORK/controller.lock 保护控制器与派生进程。查看 state.json 和 attempts 下的 jobs、version、events、
resources、workers、errors、exit。首四个正式块测量资源，按可用核、内存、I/O 调度，单进程单线程。
中断后先核 PID、创建时间、心跳与锁，确认无存活任务后同命令续接。保留失败现场，核签名后复用日块。
仅汇总失效时保留完整日块，交付失败用下列对应步骤。按 science.json 人工审读，把总报告首段、独立一行
三个连字符、含批次号的分析写入 WORK/review.md。生成后检查五份正文、链接、索引，单独提交本批六个文件再确认。

~~~bash
"${RUN[@]}" --review "$WORK/review.md"
# 本地提交后
"${RUN[@]}" --confirm "$(git rev-parse HEAD)"
~~~

最终交付以 WORK/delivery.json、五份 Markdown、索引和 CPU2 原件回执共同验收。
