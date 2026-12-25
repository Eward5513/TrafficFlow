# CPU2 离线双路卡尔曼融合审计

在指定的 exp/mstt-observation-correction 工作树、CPU2 已配置环境下运行。仅使用[上一批终稿](../report/cpu2/timee_kalman_io_bounds_cpu2_v1/review_45c5b950b1264276dc3e0164/REPORT.md)绑定的逐点原件。禁止训练、推理、GPU 探测、写入父批或重选锁。

## 命令与依赖

~~~bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_dual_kalman_fusion_cpu2_v1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"
RUN=(python -B -u -m analysis.mstt_observation_correction.dual_kalman_fusion.controller)
"${RUN[@]}" --run
~~~

1. 按终稿 SHA、回执及索引进入 acceptance。验证训练原件 8 份、旧锁 4 把、父逐点 4 代、汇总 5 代及复用清单。核对主轮投影后 E0 和历史 H、H 的末片扰动检查、train42、fit、freeze 和日期、道路、目标槽键。日块来自末片 x_raw 与 native 已对齐的父批。旧双划分文件只作完整性与身份复核。父训练目录保持原位。
2. 仅将各频 20 条 validation 明细、旧锁常量和摘要交给拟合器。四频各一次 D、E，共 8 项。固定通道 I/O/N0/N1、p=1−c、增量 α(H−U)+β(X−pH)，F−U_I 为归档增量。D 取裁剪加权中位区间左端，单侧导数复核。E 从 D 开始，在零与两路 (1,0)、(1,8) 五顶点的凸包内按全量绝对误差优化。小主问题以首轮损失平移、放大一万倍，双单纯形容差 1e−9，单线程、种子 42。逐轮记录全域仿射下界，最终证书用对偶权重重算。并列按已访问点的损失、系数字典序。独立分块复算和 1e−9 gap 均通过后，验证清单、轨迹与锁分别取 SHA-256。所有锁归档校验后写入统一屏障。
3. 每频 5 采样，验证 4 日、测试 5 日，槽 11–287 和原序 1,406 道路。180 个日块，每块 389,462 点，900 组日和 1,800 项双口径输出。每块共享读取。A/B/C/D/E 各用流入、流出、等权、验证凸融合、联合四系数增量同步移动两项流量。X4 从各行独立抬升至对应 X，正新增残差补期初，负补期末。核对父 KIO 两列逐点摘要和五采样全精度日矩阵。保留负预测和微小变化。恒等式 1e−9，平方另加 2e−13 乘能量，原生残差另统计 1e−4。
4. 收益为参考误差减候选误差，先五采样等权，再四频等权。RMSE 先分频开方。逐维掩码为流入与流出有无观测、净观测符号、增量符号、绝对分歧 0 / (0,.01] / (.01,.1] / (.1,1] / >1、真实流入 0 / 1–4 / 5–19 / ≥20、A 无下界误差符号。仅评分和解释使用真值。AD、AE、DE 各取最大流入改善、最大损害、入好出坏中最大流出损害、仅流出有观测中最大流入改善，按频率、采样、日、槽、道路顺序取首。D、E 分量按同步路径分摊。相消点用负的原误差符号，零取零。逐层核算闭合。
5. 单控制器锁由 fork 子进程继承。拟合驻留验证数组，每频最多 30 个工作线程按最多 60 片固定次序归约，日块进程单线程。先测四个正式块，目标 120 核，按亲和性、cgroup、外部 CPU、内存、盘、I/O 调节派发，限制 40 读、12 写、4 分频归档。检查 WORK 下 state.json、attempts 下版本、任务、进度、各频 gap、资源、进程、错误与退出。正式输出根的 xuancheng26/training_results_3s/audits/mstt_observation_correction/本批号/products/report/all/ 内分别封存复用、拟合、逐点、汇总、终稿。每代回执与索引独立。
6. 日块 points.npz 的 B/C/D/E 是四个有符号增量。A、U、H、X、y 经 proof、inputs.json 的 days 与父批精确身份恢复。以 1406 作商余数，商加 11 得槽，余数查 edges。下界抬升与补偿可由冻结输入和增量无损重建。回读所有日块，复算十个端点、抬升、补偿、相对 U 与六对组间逐点绝对及平方误差差值，核 SHA-256。tails.f64 的小端 FP64 片段位置与长度见 statistics.json 的 offsets，单位为元素。summary.json 保存未舍入面板、分解、分层、实例、最大差样本与父批对账。

## 恢复和交付

先对照 PID、启动时间、锁和心跳，确认旧控制器及子进程退出。原命令按阶段依赖签名恢复，已封存对象逐文件核路径、大小、SHA-256，未完成的暂存与异常日志保留。原始数据或签名冲突时先排查来源。修复涉及算法或输入时换受影响代次，从最早受影响阶段恢复。仅补交时从下面相应一步继续。按本批实际结果在 WORK 写中文 review.md，首段结论与后文用单独一行三连字符分隔。复核五份报告与本批索引行后单独本地提交，随后验证提交并生成 WORK/delivery.json。不推送。

~~~bash
"${RUN[@]}" --review "$WORK/review.md"
"${RUN[@]}" --confirm "$(git rev-parse HEAD)"
~~~
