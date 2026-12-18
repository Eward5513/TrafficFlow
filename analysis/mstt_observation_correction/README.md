# GPU4 历史先验与单路新息修正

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
"${OBS[@]}" --stage preflight
nohup setsid "${OBS[@]}" --resume --stage all </dev/null >>"$OPS/controller.log" 2>&1 &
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
同一 run 从 committed last 恢复。控制器按 20 秒间隔检查设备，重 I/O 发布串行执行。

```bash
"${OBS[@]}" --resume --stage train
"${OBS[@]}" --resume --stage finish
"${OBS[@]}" --resume --stage archive
"${OBS[@]}" --resume --stage audit
"${OBS[@]}" --resume --stage report
```
