# GPU4 历史先验与单路新息修正

GPU1 的 [双 FFN、双 TSF 与 Active1152](flow_stock/README.md) 独立复用四频原始 TimeE，
另有专用配置、调度器和报告。本页下文的 A 代表历史先验。

后续的 [144 项局部观测修正与 Q4 策略](local_calibration/README.md) 使用独立入口、
逐点模型与结果目录。下文保留历史 A/B/C 实验的操作说明。

仅在 exp/mstt-observation-correction 工作树根目录运行。固定矩阵在
[MSTT/configs/observation_correction](../../MSTT/configs/observation_correction/matrix.json)。
A 在门控前截取前 11 步，门控后补末步零 Value32，保留 12 步身份。B 只构造共享逐路 MLP 和投影，
配置中继承的时空宽度仅用于描述父配置，实际结构见 architecture。C 严格载入同频 A 主权重，
固定所有旧模块为 eval。只优化预期观测头和有符号增益头。无递推或解析最优性。
所有组每采样每天使用 11–287 共 277 个末步标签，训练采样和模型种子均为 42，验证测试为 42–46。
主选择用五采样验证 inflow MAE 均值，副选择用四状态物理 final MAE 加 0.5 倍 raw MAE，
同分取早。history 的 train_total_loss 与 val_objective_loss 保持四状态定义。
C 的 train_obs_z_mse 是六通道部分观测标准化 MSE，train_backward_loss 为两项之和，
观测预测进入新息时停止梯度。两个头的梯度范数记录在裁剪前。

## 操作

在 GPU4 的交互式 Bash 中设置环境。父进程保留本机 TMP，GPU UUID 锁由子进程继承。
子进程数据映射、任务缓存、暂存均在 CPU2 的 .trafficflow-scratch/$B 下。仅通过
task_runtime.publish_result 发布到原规范位置，保留 last 和暂存，逐文件核验。全程不推送。

```bash
source ~/.bashrc
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
B=timee_obs_correction_gpu4_v1
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_correction/$B"
OBS=(python -B -u -m MSTT.run_observation_correction)
# 仅在获得执行授权后使用。首次预检创建清单，已有清单时加 --resume。
"${OBS[@]}" --stage preflight
# 保持前台会话连接。另开终端检查状态。
"${OBS[@]}" --resume --stage all >>"$OPS/controller.log" 2>&1
```

查看状态与停止派发时，在另一终端设置相同环境和变量。按需选择命令。

```bash
"${OBS[@]}" --stage status
tail -n 30 "$OPS/controller.log"
tail -n 12 "$OPS"/attempts/*/*/*/worker.log
"${OBS[@]}" --stage stop
# 等在途任务退出后恢复
if test -f "$OPS/STOP"; then mv "$OPS/STOP" "$OPS/STOP.$(date +%s)"; fi
"${OBS[@]}" --resume
```

按需单独运行下列阶段。train 包含发布和 CPU2 核验。finish 只接受已训练到终点的 run。
停止标志只阻止新派发。异常时检查 status.json、attempts 内的 failure.json 与 worker.log，
同一 run 从 committed last 恢复。如果首轮中断，已有监控记录但没有 last，
完成检查会阻断自动续训，保留现场。控制器按 20 秒间隔检查设备，重 I/O 发布串行执行。

```bash
"${OBS[@]}" --resume --stage train
"${OBS[@]}" --resume --stage finish
"${OBS[@]}" --resume --stage archive
"${OBS[@]}" --resume --stage audit
"${OBS[@]}" --resume --stage report
```

## 审计表与明细

每频的 `data.json` 记录窗口、真值与边界检查，`weights.json` 记录选轮与模型身份。
`isolation.json` 使用验证日 slot 11、84、117、171、212、287，归一化输出绝对容差 1e-6、
相对容差 1e-5。`replay.json` 按批次记录与归档的差异。分位数为 50%、95%、99%。
固定增益以训练采样 42 的 FP64 充分统计量拟合，伪逆相对阈值为 1e-10。

### A 的历史响应

各频 `history_response.json` 保留验证集 4 日 × 5 采样的同日面板。每个面板按上述六槽顺序，
用批维 roll(1) 选择供体。`slots` 和 `sample_index` 是原评分键，`donor_slots` 仅标记供体。
前三项分别同步置换 x 与 x_raw 前 11 步四状态、速度与计数、全部六通道，固定时间和末步。
time_only 仅置换窗口起止槽，核对 TOD 与 JointHour，星期和日型保持不变。
`changed_by_window` 给出各字段逐窗改变元素数，`valid` 依据模型输入 x 或起始槽实际变化判定。
无变化的窗口不计入响应和误差，整面板无变化记为 no_intervention。

`history_summary.json` 按日期、采样及全频面板汇总，每频每项总计 168,720 个道路窗口。
`effective` 计有效道路窗口，每个有效时窗保留全网。`hidden`、`raw_pred`、`final_pred`
按所有元素统计绝对变化，后两者使用目标 z 坐标。`raw_inflow` 和 `final_inflow` 为物理流入变化。
`n` 是对应标量数，分位数对合并的标量直接计算。物理流入 MAE 在相同接收窗口上累计绝对误差，
`final_mae.delta_mae` 为干预后减原始值，正数表示变差。仅 history_all 对应原 A.history，
有效面板的 hidden 最大绝对变化须大于 1e-6，否则标记 failed 并列入阻断项。
诊断只用于验证子面板，不参与选轮。单独置换可能破坏物理关联，四项差值不可相加或视为独立因果贡献。

每日每采样 NPZ 的前两维依次为 slot 11–287 和 batch.json 中的字符串 edge_id 顺序。
A/B/C/E 为投影后物理流入，e 为标准化流入新息，r 为物理流入真值减 A。
k 是流入对应的六个标准化增益。delta_raw 与 delta_final 分别为投影前后四状态物理变化。
paired 表用左减右，负数表示左侧更好。groups 表的 gain 为 A MAE 减 C MAE，net 为该档改善总量。
流量档从 0 开始，依次为 0、1、2、3–4、5–9、10–19、≥20。observed_truth 按
2 × 观测非零指示量加真值非零指示量编码。WAPE 为百分数。

同代原件（含逐点块、图、QC 和 manifest）在 CPU2 验收。报告目录只生成 Markdown 并更新本工作树实验索引，不自动提交。已有批次按原 relative_path 恢复，训练证据按历史索引或明确的已验证回执定位。
