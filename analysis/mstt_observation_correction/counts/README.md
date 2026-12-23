# TimeE 四状态计数约束

`timee_count_ste_gpu4_v1` 在 GPU4 的 `exp/mstt-observation-correction` 工作树运行。
[配置](../../../MSTT/configs/observation_correction/counts.json) 在 Temporal Mix E 上叠加三套独立实验号与投影。
按频率生成 12 个 run，模型与训练采样 42，评估采样 42–46。100 轮，347 步含尾批，原生验证流入 MAE 选轮。
四频 A 取旧 matrix.controls，H 取旧历史 A。读取前批只读 restore 视图与 CPU2 正式权重。

## 执行

在该工作树根目录使用本机 Bash 已配置的 trafficflow 环境。
CPU2 挂载由现有 GPU4 守卫与归档接口双重检查。预留至少 600 GiB、10 万 inode。
窗口映射预计约 60 GiB，冻结源约 30 GiB，读出与候选约 80 GiB，发布前后训练树、监控及恢复空间另留余量。
本机 TMP 仅协调与记录状态。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
B=timee_count_ste_gpu4_v1
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_correction/$B"
python -B -u -m MSTT.run_count_projection --stage all --detach
```

以下命令按需使用。第一次也可只做 `--stage preflight`，之后加 `--resume`。
状态和软停分别读取状态、阻止新派发。接管先看进程和心跳，原控制器退出后再恢复，同一把锁阻止重复控制器。

```bash
python -B -u -m MSTT.run_count_projection --stage status
tail -n 20 "$OPS/controller.log"
python -B -u -m MSTT.run_count_projection --stage stop
python -B -u -m MSTT.run_count_projection --resume --stage all --detach
python -B -u -m MSTT.run_count_projection --resume --stage archive --detach
python -B -u -m MSTT.run_count_projection --resume --stage audit --detach
python -B -u -m MSTT.run_count_projection --resume --stage deliver --detach
```

正常使用 all。各任务独占空闲 UUID，子进程继承现有共享锁。每 15 秒更新状态。用 attempts 的请求、
握手、日志、退出和 receipts 核对。train 按原运行号接续已提交 last，终轮只补正式评估。
archive 串行调用 publish_result，保留 CPU2 暂存并核对归档。audit 复用训练，deliver 只补汇总交付。
每频训练及来源封存后依次处理验证、连续拟合、系数封存、测试、配对评分。
原件按单实验 audit 或联合 products/report/all 分代，在 CPU2 原位逐文件验收。
报告写入本目录上级 report/gpu4 下的批次和代次。人工复核、补全解读后精确暂存本批 Markdown 与索引，独立本地提交。

## 人工复核与最终验收

主流程全部结束后，审阅本批 REPORT.md 和四份分频附表。将审阅后的 UTF-8 结论经标准输入传给
`python -B -u -m analysis.mstt_observation_correction.counts.review`。
正文需用相对链接 `../<报告代次>/REPORT.md` 指向实际验收的代次。
该入口持有同一控制器锁，核对全部阶段的尝试、依赖摘要和完成记录，复读 CPU2 各文件核对 SHA-256。
接管前已启动的进程无法由新父进程取得退出码，保留 adopted 与空退出码，仍要求签名和结果文件齐全。
复核按内容生成独立代次，保存汇总验收清单、最终心跳、控制器日志和 CONCLUSION.md。
只将结论和索引登记到工作树。回执见 `$OPS/review.json`。此步骤不启动训练、推理或重新拟合。

## 预定口径

- 顺序 I、O、起止存量。E 保留原 FP32 公式和原标准化往返。新投影以原 FP32 Head 车辆数与 Softmax 为输入，
  解算用 FP64，权重下限 1e−12，硬值回到 FP32 直接监督，另记往返误差。守恒绝对容差 1e−4，非负、整数严格。
- N 枚举全零下界活跃集，按可行代价最小、同分掩码编号最小，选中面解析反传。R+ 取 N 两流量的最近偶舍入，
  固定后按原权重解析解存量。J2/J4 屏蔽重复组合，J4 在每个候选上先舍入共同自由度。
  代价绝对差 1e−10 内优先 R+，然后字典序。温度 1，硬前向，训练时用选择 STE，J4 另加存量 STE。
- 第 1、10、50、90、100 轮第一个真实训练批记录裁剪前梯度。原残差绝对值 ≤0.001 归入近零。
  空层无条件估计，单候选选择梯度须为零。固定分母是全批四通道元素数。范数分解误差上限为
  5e−5 × max(1, 参照范数)。每次回读验证。count_evidence 的 sums 为分子，分母为 n，gap 使用 multiple。
- 同次冻结 forward 按源保存每采样 z、w、native，主键由频率、划分、采样、清单日期、槽和字符串道路顺序还原。
  评分日包中 pairs、valid、J2/J4 的 stocks、cost、choice 与六列按相同顺序平铺，重复候选代价为正无穷。
  末轮六列、顺序与校准输出按同版代码、原始输入及封存系数可重建。R0 仅流入。
- 每频 c 由训练有效窗口求一次。用验证全集 FP64 MAE 的次梯度在 (λ, λK) 三角形连续切平面求解，
  每次只删除仿射下界已高于现有可行值的区域。剩余域顶点下界与可行值的差 ≤1e−9 时停止。F 共用 A/E，
  V 分格拟合。训练与原生选轮均不导入校准。额外顺序只用 F。宽搜索和固定档位见 score.py、search.py，
  日期区间将同一天的五采样、全部槽和路捆绑，穷举日期有放回重采样。
