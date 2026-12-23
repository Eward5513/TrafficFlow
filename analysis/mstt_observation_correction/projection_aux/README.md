# TimeE 投影 MLP 辅助监督

在 GPU4 观测矫正工作树根使用本机 trafficflow 环境。所有命令共享一个批次。
[实验配置](../../../MSTT/configs/observation_correction/projection_aux.json) 叠加到同频原始 E。
A 将有符号误差投影到总量为绝对残差的单纯形，B 先分配可达的流入，再投影其余三项。
FP64 在车辆数尺度计算，保护区为绝对残差 ≤0.0001。仅训练批以有效道路数乘四为分母，
对同一前向的 softmax 做权重 MSE。主任务全局裁剪 5 后，加 1.0 倍仅限 MLP 的辅助梯度，
再记录更新并执行一次 AdamW。审计探针和历史的轮次从 0 计。报告从 1 计。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TRAFFICFLOW_BATCH_ID=timee_projection_aux_ab_gpu4_v1
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_correction/$TRAFFICFLOW_BATCH_ID"
python -B -u -m MSTT.run_projection_aux --stage preflight
python -B -u -m MSTT.run_projection_aux --resume --stage all --detach
```

仅在获得对应执行授权后使用。预检固定八项新训练、八项只读复用和依赖关系。
任务暂存走 CPU2 的 .trafficflow-scratch，窗口映射约 60 GiB，可核验后只读共享。
每进程预留 48 GiB，验证映射缓存上限 24 GiB，预检磁盘余量 600 GiB。
首次退出后仍保持四卡硬上限。CPU 进程不见 GPU。全流程恢复重复第二条 Python 命令。
下列命令按需查询、软停或只补指定阶段。查看 controller.log、dispatch.jsonl 和 attempts 下的
worker.log、握手与退出记录。先查状态，确认原控制器退出再接管，既有 worker 按启动时刻接管。

```bash
python -B -u -m MSTT.run_projection_aux --stage status
python -B -u -m MSTT.run_projection_aux --stage stop
python -B -u -m MSTT.run_projection_aux --resume --stage archive --detach
python -B -u -m MSTT.run_projection_aux --resume --stage audit --detach
python -B -u -m MSTT.run_projection_aux --resume --stage deliver --detach
```

每频先归档 A、B，核对历史 E0、H、主副权重与 100 轮更新，再校验验证主键。
优先用主权重预测包，缺失列及末轮单独冻结推理。验证全集连续拟合并验收后才读测试审计。
H 仅作校准先验。理论分配仅在两划分读出封存后计算。原生 U、共用 E0 校准 F、单独校准 V
都按同一键配对。原件 keys.json 记录日期和道路顺序，按采样、日期、末槽、道路展开。
每采样教师 A/B 数组仅含 valid 为真的行，保护区全量回填原生。分层编号 0–5 含右界。
每轮梯度分位为最小、P05、P50、P95、最大，分母为零另计。每频 scores.json 和联合
summary.json 保留未舍入结果。审阅最后一代后将含批次、summary 代次及四份相对附表链接的
Markdown 通过标准输入交给 `python -B -u -m analysis.mstt_observation_correction.projection_aux.review`。
此命令逐文件回读、交付报告和索引并生成 review.json。按仓库规则单独本地提交。

## 执行前复核

基线 `37cf8e9ffb32bc44e2d2ba77555457608e171484`，GPU4，exp/mstt-observation-correction。
开始时本地无差异，origin 跟踪引用和 GitHub 同名分支一致。检查了七个工作树的
`task_runtime.gpu_lock_dir`，均从同机 TMP control 目录解析，未发现其他运行中的 MSTT 入口。
本批不改通用锁、历史配置或推理结构。核查结论如下。

- 实际派发只含 A/B 各四频。run 透过原始配置和 canonical 解析回读。发布沿用
  `publish_result(cleanup=False)`，保留末轮，checkpoints 与暂存逐文件校对。
- 当前训练批只用一次主干前向。手算例正残差 4 对应两组分配量 (3,1,0,0) 与 (4,0,0,0)，
  四态 MAE 均为 2，流入误差 2 与 1。负残差同时翻转方向。零预算投影返回零，
  保护区无梯度，空批分母保护只用于零分子。投影 MLP 仍在主图。
- 主反传和梯度裁剪在辅助写入前。五次探针比较全部参数，主梯度与实际合成分别记录。
  同一优化器一步，原生验证五采样均值与历史选择字段逐轮核对。恢复核对参数签名和累计步数。
- 校准进程仅读验证预测和训练充分统计量。独立封存成功才允许测试读取。无整数路径。
  CPU 评分和发布不持卡。训练和缺列补推理走同一物理 UUID 锁，
  预留在启动前持久记录，并在 worker 重新检查文件身份、锁互斥与 CUDA 映射。

## 首轮故障与原始标签核查

探针回读统一使用 JSON 数组。首轮遇到真实标签残差后，追溯到独立 FCD 边界快照与
进出事件的原始发布记录。4 月 3 日有 12 点，17 日有 2 点，均为同路连续两片的
−1、+1 辆。预检固定原始清单 SHA-256，核对 29 天四份 CSV、全量标签、镜像、
四频各 11 套实际窗口映射、道路与片号，在 CPU2 操作目录保存 physical.json。
训练每批按键同发布真值逐通道精确比较，每轮检查全覆盖，不改真值或削减样本。
记真值残差为 e，逐点检查 Σd = m − sign(r)e。原 A、B 公式本身无须守恒假设即可计算。
验证和测试仍要求真值残差严格为零，两教师的理论最优性检查保持原口径。

仅当整批无已完成阶段、无存活 worker、无任何整轮与检查点，且计划只变更实现签名时，
用 `--resume --repair-uncommitted --stage all --detach` 保存旧计划及失败现场并从头恢复。
保留第一项实际 GPU 释放记录及四卡硬上限。
