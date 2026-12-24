# GPU1 上的 TimeE 有符号守恒投影

仅供 `exp/mstt-observation-correction` 上获授权的正式批次使用。[矩阵](../../../MSTT/configs/observation_correction/signed_projection.json)
从每频原始 TimeE 生成 A/B/C/D 四组。A 无辅助，B 线性，C 车辆数平方，D 权重平方乘残差幅度。
同频 E0 和只用前 11 片的 H 走 GPU4 历史清单与 CPU2 原回执，不调度控制训练。

## 执行和恢复

在 GPU1 已激活 trafficflow 环境的工作树根执行。核对 `~/.bashrc` 和四根。先以 `findmnt`、
本机 fstab 和已确认的 CPU2 导出核实来源与可写性，禁止在挂载丢失时运行。当前 GPU1
正式输出根就在 CPU2，若变更为跨盘，另设已核实的 `TRAFFICFLOW_CPU2_OUTPUT_ROOT`。
使用地址别名时以已核实的精确来源设置 `TRAFFICFLOW_CPU2_MOUNT_SOURCE`。以下示例适用于已核实的同盘布局。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=timee_signed_projection_abcd_gpu1_v1
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
findmnt -T "$TRAFFICFLOW_CPU2_OUTPUT_ROOT" -o SOURCE,TARGET,FSTYPE
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_CPU2_OUTPUT_ROOT" -o SOURCE)"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_correction/$TRAFFICFLOW_BATCH_ID"
RUN=(python -B -u -m MSTT.run_signed_projection)
"${RUN[@]}" --stage preflight
"${RUN[@]}" --resume --stage all --detach
```

先核对 batch.json、physical.json 和 controllers 下的版本与挂载。已有清单时预检也加
`--resume`。启动或接管均使用第二条命令。下列各条独立按需执行，stop 只暂停后续派发。
接管前检查原控制器，避免重复启动。归档模式只补已完成训练的发布与验收。审计模式不发训练。
归档或索引失败保留原件和相同 run，使用原始交付键补交。最终再全流程接管核对所有回执。

```bash
"${RUN[@]}" --stage status
tail -n 30 "$OPS/controller.log"
"${RUN[@]}" --stage stop
"${RUN[@]}" --resume --stage archive --detach
"${RUN[@]}" --resume --stage audit --detach
"${RUN[@]}" --resume --stage deliver --detach
```

本批从首次扫描起遍历所有授权 UUID，始终无批次卡数上限。每进程 3 个线程，按物理 UUID 继承本机
共享排他锁。只对就绪任务取锁。GPU 无其他计算进程、已用显存低于 1024 MiB、利用率低于 10%、
可用显存至少 12000 MiB 时才尝试。CPU 归档和校准不占卡。首轮和补位的候选与拒绝证据见
dispatch.jsonl，逐次尝试的命令、PID、启动时间、设备映射和退出见 attempts。
本机临时盘仅暂存正式任务及已有映射，预检只读核验 44 份缓存与源 NPZ。逐份发布后验收
CPU2 对象及本机原件。按清单中的相对路径检索，勿移动历史 seed_42 目录。
训练签名覆盖训练代码、模型、公共组件及配置。阶段另锁调度、协议、交付、审计代码和父回执。
仅在没有有效整轮、检查点、发布或在跑任务且修复只改变训练实现签名时，可用
`--resume --repair-uncommitted --stage all --detach` 保全失败现场后从头再发。

## 科学口径与验收

四态顺序为流入、流出、期初、期末。末片 hidden 和标准化 raw 输入原始 100→32→4 MLP。
每点 `w=0.25+(u-mean(u))`，alpha_proj 固定 1。按 FP32 原尺度残差和正负正负符号投影。
训练方向用停止梯度的绝对残差 m 与需求符号 t，`e=relu(-t*w)`。B/C/D 分别对
`m*e`、`(m*e)^2`、`m*e^2` 全项平均。只对 MLP 取辅助梯度，主梯度全局裁剪 5 后加一次。
手算 r=4 例的直接末通道导数为 1、2、0.5，B 的中心化前四输出梯度为 −0.25、−0.25、−0.25、0.75。
每轮 347 步，首批探针位于第 1、10、50、90、100 轮。训练真值按原始键保留 14 个例外。
权重和容差 1e−6，FP32 回放、原生守恒容差均为 1e−4 辆，FP64 代数误差 1e−9。
实测有符号权重允许越界，E0/H 仍检查概率范围。主选轮使用五采样验证原生流入 MAE，平局取早。

78 个阶段含 16 个训练与各自发布、8 个复用、每频 9 个冻结和审计阶段、汇总与验收。
按种子、日期、末槽、道路顺序对齐各频率与划分。逐点原件保存 z、w、r、p、共享 y、X 与 H。
位移按 p−z，均分与同 logits Softmax 按原 FP32 往返重建。类别编码 0–3 为反向、同向超预算、
可达、零残差。非零绝对残差按 1e−4 至 1 的五个十进制右边界分为 0–5，零单列 6。
方向和不动严格判定，过冲与到达容差 1e−8，未阈值化总账另存。详细逐轮梯度在冻结代次。
验证拟合只读训练 42 的固定充分统计量与验证预测，连续三角约束求解间隙至多 1e−9。
按频封存五套参数后开放测试。U 为原生，F 迁移同频 E0 系数，V 各自验证拟合，后两者只替换流入。

人工核对 summary.json、分频 scores.json、附表及实际派发后，将含批次、有效 summary 代次及
四个相对附表链接的中文总报告经标准输入交给以下入口。它复验 78 个回执、所有 CPU2 对象和
实际锁，封存操作日志及 5 份报告，在本工作树更新索引。检查 review.json 和精确差异后仅本地提交报告和本批索引。

```bash
python -B -u -m analysis.mstt_observation_correction.signed_projection.review < "$OPS/review_body.md"
```
