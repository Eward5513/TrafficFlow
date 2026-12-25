# CPU2 上的 TimeE 同步校准与四态下界

只运行获授权的离线批次 `timee_kalman_io_bounds_cpu2_v1`。没有训练、前向、拟合、GPU 探测、GPU 锁、自动提交或推送。父批只读。CPU2 配置的环境在指定工作树根执行。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_kalman_io_bounds_cpu2_v1
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"
RUN=(python -B -u -m analysis.mstt_observation_correction.kalman_io_bounds.controller)
"${RUN[@]}" --run
```

## 正式任务与验收顺序

1. 依赖 [GPU1 终稿](../report/gpu1/timee_signed_projection_abcd_gpu1_v1/review_574ad32af6e48b962d9a038c/REPORT.md) 和 [CPU2 修复后终稿](../report/cpu2/timee_conservation_error_cpu2_v1/review_f96d9372574ee59fad99cbd7/REPORT.md)。分别锚定 3c12aea196a2da47f573cf2b25af5ec37529f5a2 和 bd593476bf07c111c585abf9cfad6e72d28c10df。核十份报告、验收清单、阶段结果与父签名，沿 freeze → validation_sources → validation_infer → validation → fit → test_sources → test_infer → test → score → summary 的已验收对象读档。仅使用 E0、H 各四频主轮。按频核对两份训练原件和预测身份、共享键、评分包，共 16 个并行复核任务。核 H 的历史末片扰动隔离，train42 充分统计、四个验证锁的 SHA、目标和时间。只读取历史推理记录。
2. 30min、1h、2h、day × 采样 42–46 × 验证 04-22…25 或测试 04-26…30，共 80+100 个正式日块。每块槽 11–287、1,406 条字符串道路，按原序 389,462 点。对齐日历、索引、道路、官方六通道与四通道窗口及封存来源摘要。只用末片 x_raw 前四通道。核 y 与 X 非负整数、守恒差和逐项下界有效性。保留所有点。U、H 只取主轮 native 并核 pred_raw，F/V 还原日期后逐点核原公式。所有减法在 FP64。δ=F−U_I。
3. 全部任务共 2,160 个配对结果。每块读一次，独立生成 U、KI、KIO 行与原样、Z、X1、X4 列。KI 仅替换流入，KIO 还给流出加同一 δ。每列从原行逐项取最大值，新增残差 ρ 正补期初、负补期末。核净流量、共同流量、同列流入、下界、残差保留、补偿幅度及有效域流量收益和 L1 双界。几何绝对误差 1e−9，平方项另容许能量的 2e−13，原生残差 1e−4。严格与容差计数分列。标签仅核验、算误差或事后分层。相邻槽仅在当日同路配对，276 对，触发子集限于触及该对期末或期初的补偿。
4. 分层预定为增量正负零、原两流量误差同正同负异号含零、流入观测零或正、真实流入 0、1–4、5–19、≥20。按无下界 U→KIO 的四态绝对误差最大收益或损害、入好出坏时流出最大损害、高流入最大损害和新增负流出最小值选例。各下界另取补偿量和补偿平方损害最大值及下界越真最大差。并列按上述频率、采样、日期、槽、原道路序优先。按同键作对照和日采样面板，验证测试分开，先五采样再四频等权。每频从全点 MSE 取 RMSE，最后等频平均。P95、P99 由全部对应点线性插值。
5. 控制器在 WORK 取独占锁，fork 子进程继承到退出。单线程计算进程，首四个正式块测量后按资源动态派发，目标 120。限制读取和写入，写入后即取下一块，整批单独并行回读 180 块。监控 state.json、attempts 下 jobs、version、events、resources、workers、错误和退出。控制器以原子目录落日块。根据两份终稿、来源清单、实现及 NumPy 版生成签名，验键、文件字节数、哈希及回读凭证后复用。中断先检查 PID、启动时间、心跳和锁，旧进程退出后按原命令接管。遇不一致保全现场，按受影响阶段签名恢复。
6. 训练目录只原位复验。新增原件均依赖 E0、H 和锁，放在 CPU2 正式输出根下 xuancheng26/training_results_3s/audits/mstt_observation_correction/本批号/products/report/all/。封存一次来源 reuse，逐频 points 和 summary，整体 summary，人工复核 review。每代独立 registry 回执，逐文件核路径、字节数和 SHA-256，阶段同步本工作树索引。按原版双划分未舍入指标和逐日矩阵对账，七位展示值仅核半末位。核 12 列、分层闭合、增益、共同方向、补偿、连续性和汇总。
7. points 下每个日期的 points.npz 存四态×点的 U、H、X、y 与逐点 F、delta。下界由 X 无损确定。各有下界输出存扁平非零抬升位置 at、幅度 d 以及 where、rho。其余位置精确为零。statistics.json 存完整键前缀、例子、误差和质检，槽与道路从商余数及 reuse/inputs.json 还原。用 science.readback 实际重建每个终值和中间量，核对逐通道预测、相对 U 的绝对与平方误差差值的逐字节摘要。tails.f64 按 offsets 的元素偏移及长度读小端 FP64 序列。proof.json 保存回读链。

## 交付

科学验收后在 WORK/review.md 写入含批次号的中文判断，复验原件和报告。仅暂存五份 Markdown 和本批索引改动，独立本地提交后再确认。仅交付失败时从对应命令补交，保留所有有效计算。

```bash
"${RUN[@]}" --review "$WORK/review.md"
# 人工核对并完成本地报告提交后
"${RUN[@]}" --confirm "$(git rev-parse HEAD)"
```

交付回执为 WORK/delivery.json。
