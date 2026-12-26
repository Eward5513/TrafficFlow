# MSTT 四模型重建

正式入口为 `python -m MSTT.reconstruct`。默认配置 [reconstruction.json](configs/reconstruction.json)
只输出 `four` 为主终点。保留连续、有符号的物理四态，不取整、不截负、不加观测下界。
[Temporal Mix E](configs/time_decomposition/tod_jointhour.json) 是四角色的共同父配置和单模型对照。
[default.json](configs/default.json) 仍供原生单模型命令使用。

## 运行示例

以下命令只供另行获得执行授权后使用。进入对应 Git 工作树，按根目录
[AGENTS.md](../AGENTS.md) 选择本机环境并设置代码根。需要已有的 NumPy、PyTorch、
Linux flock、nvidia-smi、Git 和已核验的 CPU2 文件系统。数据、结果和临时根来自本机配置。
下面的 0、1 是示例物理卡号，实际只填获准设备，也可填完整 UUID。批次名须唯一。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
python -m MSTT.reconstruct run --batch verify30 --frequency 30min --reuse MSTT/configs/reconstruction_history.json --gpus 0
python -m MSTT.reconstruct run --batch fresh30 --frequency 30min --gpus 0 1
python -m MSTT.reconstruct run --batch history4 --reuse MSTT/configs/reconstruction_history.json --gpus 0 1
python -m MSTT.reconstruct run --batch newL --frequency 1h --reuse MSTT/configs/reconstruction_history.json --train-roles L --gpus 0
python -m MSTT.reconstruct run --batch paired --reuse MSTT/configs/reconstruction_history.json --variants three four three_r2 four_r2 --gpus 0 1 --limit 2
python -m MSTT.reconstruct status --batch verify30
python -m MSTT.reconstruct resume --batch verify30 --gpus 0
python -m MSTT.reconstruct calibrate --batch verify30 --gpus 0
python -m MSTT.reconstruct score --batch verify30
python -m MSTT.reconstruct deliver --batch verify30
```

每条 run 是独立例子。其余命令按故障阶段选用。首次建议只跑 verify30，期望零训练、四次复用、
一套标定和一次联合终评。默认四频从头训练 16 个角色。指定 `--frequency` 只解析该频率。
`--config FILE` 可另给同字段 JSON，`frequencies × model_seeds × train_sampling_seeds`
构成条件矩阵。`observation_key` 与 `schedule_seed` 必须匹配已发布的数据包。
`validation_sampling_seeds` 和 `test_sampling_seeds` 是独立的非空无重复面板。
`resources` 的 CPU 核、主存 GiB、GPU 空闲 MiB 和并发 I/O 数约束派发。模型种子控制本角色
全局 RNG 和训练顺序，父版独立时间表生成器沿用 identity_init_seed。训练采样与 scaler 拟合采样分别记录。

## 输入与方法

使用 `xuancheng26/training_data_3s/datasets/variable_<freq>_<observation_key>/` 的
`independent_fcd_v1` 和共享划分、图、日历、目标 scaler。5 分钟统计，3 秒信号相位。
严格按原序 1,406 个字符串 edge_id。每个自然日 288 片，12 片窗口末片目标槽 11–287。
当前样本为训练 20 日、验证 4 日、测试 5 日。以 manifest 为准，不跨日。
任务 AllSpC2All 的 x_raw 为 [B,12,N,6]，依次为 inflow、outflow、accumulation_start、
accumulation_end、average_speed_raw、speed_observation_count。未观测速度按官方零填充并保留计数。
X 取末片前四通道。目标 y_raw 为 [B,1,N,4]。raw_pred 和 final_pred 是投影前后标准化输出，
分块里角色名表示反归一化 final，后缀 _raw 表示反归一化 raw。原生归档的 pred_raw 也是物理 final。

| 角色 | 动态输入 | 直接监督和选轮 | 历史来源 |
|---|---|---|---|
| T | 12 片 | 全网 | Temporal Mix E |
| H | 12 片 | C2+C3 | High703 从头训练 |
| L | 12 片 | C0+C1 | Low703 从头训练 |
| R | 前 11 片 | 全网 | 观测矫正 A，prior |

训练日完整 288 片的全量流入均值按原索引稳定排序。切点 kN//10，按 D1–3、4–5、6–7、8–10
合为 421、282、281、422 路。两半各 703，包含训练真零道路。程序从共享 sequence_targets_12step
生成训练统计和原序类表副本。已有统计或类表时核对一致性。只在工作树外的联合结果中保存重建表。

四套独立的 Value32、NID16、TOD8、JointHour8、Adaptive32 和单层共享 TSF。
JointHour 行为 arranged_rest × 24 + slot // 12，读取正式调休日历。R 在值 MLP 和辅助门控之前截断
六通道，之后补一片零 Value32，12 片身份不动。全路完成注意力、flatten 和动态守恒投影。
每个角色在责任路上优化四态 MAE(final) + 0.5 MAE(raw)，单位为辆。100 轮，批量 16/32，
AdamW 1e-3，衰减 1e-4，预热 5 轮后 cosine，裁梯度 5，三种 dropout 均为 0.1，无 AMP、TF32 或早停。
主轮取各验证采样流入 MAE 等权均值最小的最早轮，副轮按同次验证的目标函数选取。只用主轮融合。

1. 训练采样中每个目标只计一次。SY = ΣY_I，SX = ΣX_I，c = (SY−SX)/SY，p = 1−c。
2. 每半验证集分别求 α。以 |M_I−T_I| 为权重取 (Y_I−T_I)/(M_I−T_I) 的下中位数并裁至 [0,1]。
   零方向只计入目标，全零取 0。四态共用 P = T + α(M−T)。
3. 全验证集联合最小化 mean |T_I + a(R_I−T_I) + b(X_I−pR_I) − Y_I|。
   0≤a≤1，0≤b≤8a。λ=a，K=b/a。a=0 时 K 不可识别，增量直接取零。FP64 支持平面裁切，
   保存全局下界、可行上界、顶点、轨迹和原式回算，绝对间隙大于 1e−9 时拒绝封存。
4. 卡尔曼式观测修正对 I、O 分别算 δ_g=λ[R_g+K(X_g−pR_g)−P_g]，Δ=(δ_I+δ_O)/2。
   Q=(P_I+Δ,P_O+Δ,P_N0,P_N1)。没有递推。_single 以 δ_I 同步修正两流，供阶段对比。
5. `three` 和 `three_r2` 的低半 P=T。单独请求这两格可完全省去 L。
   仅带 `_r2` 时按 C0、C1 的验证 X_I=0 点拟合保留率。以 T 的单路修正 B 为共同参照，
   最小化 mean |Y_I−(1−γ)B|，取最小最优 γ，r=1−γ。无触发或全零方向取 r=1。
   只对低半 X_I=0 的 Q_I 乘一次 r。它可能引入守恒残差。四格高半必须相同。

## 复用、封存与恢复

[历史配置](configs/reconstruction_history.json) 的 runs 或 template、experiment_id、layout 及可选
sha256 只指定候选。T、R 用 legacy，H、L 用 training。新角色以 timee_reconstruction_v1_ 加角色命名，
可以用同一格式指定既有正式来源。`--train-roles` 明列重新训练的角色，其他角色必须通过 CPU2 原件
清单、身份、数据、历史、选轮及严格加载。缺失时停止。旧测试文件只登记存在性。任何来源均重新推验证预测。
权重可复用不代表可续训。历史 run 不修改。详见[实现说明](IMPLEMENTATION_REFERENCE.md)。

控制目录为本机 `trafficflow/control/mstt_reconstruction/<batch>/`。同机器同批只允许一个控制器，
工作进程继承控制器和物理卡 UUID 锁，持有到退出。首批上限四卡，首次真正使用 GPU 的任务退出后
永久解除，同一批跨阶段共享，始终服从设备授权及硬上限。异常先隔离，排查后恢复。
status 可看 PID、启动 ticks、心跳、进度、退出记录、日志名及完成回执。日志在
`task_runtime.task_dir("reconstruct_"+batch)/logs`，最终随联合原件归档。控制器前台持续推进，
断连先查 status。已有活进程时拒绝重复控制。

- resume 从已锁定计划恢复，重新核对权重、代码及输入。按最后提交轮恢复 RNG、优化器与调度器。
  首轮中断处理 pending，主副同轮复用原生完整预测。训练结束只写 weights_ready，保留 last。
- calibrate 需要预先完成验证基础预测，之后自动回放和终评。整批方法包与验证原件均验收后
  写 opening.json。改变科学条件须用新批次。已暴露批次不能再拟合或覆写。
- score 需要已完成原生终评和测试预测，独立补评分与交付。deliver 只补已完成的原生发布、
  归档和报告索引。保留源目录。同批发布调用 task_runtime，CPU2 每个训练原件按原相对路径独立验收。
- CPU2 联合根为 `xuancheng26/training_results_3s/audits/mstt_reconstruction/<batch>/products/report/all/`。
  同一代次有 _seal、_validation、_test 三个目录。每个条件的 _seal 子目录含 manifest.json、
  inputs.json、graph.npz、角色 .pt 及来源 .json。_validation 存 data.json、base、calibration.json、
  replay、verified.json。_test 存 opening.json、predictions 和 REPORT.md。两个面板均另存 targets、
  scores.json、日块摘要、轴和来源。均值和样本标准差按采样汇总，跨频等权，模型种子分列。
  增益为参照误差减变体误差。只对请求的配对做分层及留日汇总。
- 工作树只写 `analysis/mstt_reconstruction/report/<batch>/<代次>_test/REPORT.md` 和实验索引。
  另按交付规则人工审读后单独提交。控制器不提交、不推送。

## 无标签部署和独立评分

令 BUNDLE 指向某一个 _seal 条件子目录或其 manifest.json，OPENING 指向同批 _test/opening.json。
在原目录加载可省略 --opening。复制部署时只需该条件的包和开放记录。CLI 独立命令使用 CPU。
输入为单日 NPZ。dataset_id、date（YYYY_MM_DD）、sampling_seed 是标量，edge_ids 与 channels
是字符串数组，target_slot 与 sample_index 是递增整型向量，x_raw 是上述物理 float32 观测。
评分文件保留相同六个身份字段，channels 改为四态顺序，Y 为 [B,N,4] 物理真值。输出使用工作树外新路径。
预测命令同时生成同目录下的 `$PRED.json` 摘要回执。移动预测文件时保留此回执，独立评分会核对两者。

```bash
python -m MSTT.reconstruct predict --bundle "$BUNDLE" --opening "$OPENING" --input "$OBS" --output "$PRED"
python -m MSTT.reconstruct score-file --bundle "$BUNDLE" --opening "$OPENING" --input "$PRED" --targets "$LABELS" --output "$SCORES"
```

```python
from MSTT.reconstruction.bundle import Method

method = Method.load(bundle_path, opening=opening_path)
states = method.predict(x_raw, date=date, target_slot=slots, edge_ids=edges,
                        channels=channels, dataset_id=dataset_id)
q = states["four"]
```

API 每次接收同一自然日的合法窗口，返回 X、各主模型、P、两路增量、同步 Q 及请求的终点。
仅三模型或仅 R2 包使用其声明的变体键。跨域输入会被拒绝。
