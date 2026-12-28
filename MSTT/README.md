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

[历史配置](configs/reconstruction_history.json) 按频率锁定 16 个来源的主权重 `sha256` 和 CPU2
回执 `receipt_sha256`。T、R 用 legacy，H、L 用 training。新角色以 timee_reconstruction_v1_ 加角色命名。
自定义来源也用 runs 或 template、experiment_id、layout 指定，两种摘要可选，提供时必须匹配。
`--train-roles` 明列重新训练的角色，其他角色必须通过 CPU2 原件清单、身份、数据、历史、选轮及严格加载。
旧测试文件只登记存在性。所有来源均重新推验证预测。历史 T/R 优先核对逐采样验证表，再查主轮训练历史。
无可核实明细时标为 `mean_only`，只复核主轮流入 MAE 和目标损失均值。已有明细残缺或互相矛盾时停止。
权重可复用不代表可续训。历史 run 不修改。详见[实现说明](IMPLEMENTATION_REFERENCE.md)。

控制目录为本机 `trafficflow/control/mstt_reconstruction/<batch>/`。同机器同批只允许一个控制器，
工作进程继承控制器和物理卡 UUID 锁，持有到退出。首批上限四卡，首次真正使用 GPU 的任务退出后
永久解除，同一批跨阶段共享，始终服从设备授权及硬上限。异常先隔离，排查后恢复。
status 可看 PID、启动 ticks、心跳、进度、退出记录、日志名及完成回执。日志在
`task_runtime.task_dir("reconstruct_"+batch)/logs`，最终随联合原件归档。控制器前台持续推进，
断连先查 status。已有活进程时拒绝重复控制。

- resume 按已锁定计划恢复。新训练在写历史和截断监控前核对最后提交轮、两组赢家、优化器、调度器及 RNG。
  首轮尚未提交时可以重启。已有提交证据却缺少 `last_checkpoint.pt` 时保留现场并停止。
  恢复会按已提交历史重建 JSONL 日志。训练结束先写 weights_ready，保留 last。
- calibrate 需要预先完成验证基础预测，之后自动回放和终评。开测前，常规和恢复流程都逐条件
  重核当前输入和角色来源、包文件、基础与回放分块、R 干预证明、标定输入与参数、验证分数和真值清单。
  整批验收归档后才写 opening.json。已开放批次禁止重新拟合或覆盖，改变科学条件须用新批次。
- 控制目录中的 `space.json` 按文件系统记录剩余用量估计和余量。默认四模型每道路窗的主要数组
  在验证阶段占 448 B，测试阶段占 304 B。另计索引、包、原生预测、训练与监控、缓存、发布和归档。
- score 需要已完成原生终评和测试预测，独立补评分与交付。deliver 只补已完成的原生发布、
  归档和报告索引。终评和 task_runtime 发布前均重验封存的初始化、配置、历史、最后轮和主副权重。
  保留源目录。CPU2 每个训练原件按原相对路径独立验收，并用下批复用流程复核。
- CPU2 联合根为 `xuancheng26/training_results_3s/audits/mstt_reconstruction/<batch>/products/report/all/`。
  同一代次有 _seal、_validation、_test 三个目录。每个条件的 _seal 子目录含 manifest.json、
  inputs.json、graph.npz、角色 .pt 及来源 .json。_validation 存 data.json、base、calibration.json、
  replay、verified.json。_test 存 opening.json、predictions 和 REPORT.md。两个面板均另存 targets、
  targets.json、scores.json、日块摘要、轴和来源。验证和测试回执各绑定完整真值清单。
  H/L 各自 703 路用于复核选轮，另列 1,406 路全网诊断。four 按全网统计。
  均值和样本标准差按采样汇总，跨频等权，模型种子分列。
  增益为参照误差减变体误差。只对请求的配对做分层及留日汇总。
- 工作树只写 `analysis/mstt_reconstruction/report/<batch>/<代次>_test/REPORT.md` 和实验索引。
  另按交付规则人工审读后单独提交。控制器不提交、不推送。

## 无标签部署和独立评分

令 BUNDLE 指向某一个 _seal 条件子目录或其 manifest.json，OPENING 指向同批 _test/opening.json。
在原目录加载可省略 --opening。复制部署需该条件的包、开放记录和与封存摘要一致的推理源码，
无需训练目录或 Git 元数据。加载、预测与独立评分核对 `inference_sha256`，缺少摘要的旧包无法通过。
CLI 独立命令使用 CPU。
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

## 独立的 TimeE 下一片预测

获得执行授权后，在 GPU4 预测工作树核对实际 NFS 导出、四个根、解释器和分支。
将 `TRAFFICFLOW_CPU2_MOUNT_SOURCE` 设为已核实的导出源，`BATCH` 设为本次唯一批次号。
以下命令同时是同批恢复入口。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
python -u -m MSTT.run_timee_forecast --batch "$BATCH"
```

本入口仅在 GPU4 进程树内将输入根指向已核实的 CPU2 输出挂载。CPU 备数、回读之后才调度四个
`variable_<freq>_p5_p15` 单模型训练。5%–35% 只备数。所有授权空卡从第一次扫描开始逐卡竞争
原有物理 UUID 锁。日志和中间件在 `task_runtime.task_dir("timee_"+BATCH)`，
控制记录在本机 `trafficflow/control/mstt_timee_forecast/<batch>/`。
恢复前先核对 controller、attempts、progress 和存活进程，原批次沿用 plan.json 锁定的四个运行号。
每个 worker 继承控制器锁，用卡进程还继承物理锁。失败记录和既有数据保留在原处。

`timee_forecast_h1_direct` 从 Temporal Mix E 父配置派生。AllSpC2All 使用部分观测 12 片预测同日
下一片全量 I、O、N0、N1。历史时刻和调休日历不移动。逐日只读映射原六通道文件，按发布索引取行，
监督使用发布的共享 H1 标签。预测视图每采样训练、验证、测试为 5520、1104、1380 窗。
训练采样和模型种子各为 42，验证和测试各用 42–46。训练 100 轮后先锁定两组验证赢家，
再原生终评。训练结果逐项按原路径发布并核验，复核直接读归档的物理投影后预测。
联合报告在 `analysis/mstt_timee_forecast/report/<batch>/v1/REPORT.md`。控制器只更新报告和索引，不提交。

### GPU4 的下一片预测与第一层融合

在 `exp/mstt-forecast` 工作树核对解释器、环境、CPU2 挂载源和授权设备。将
`TRAFFICFLOW_CPU2_MOUNT_SOURCE` 设为核实过的 NFS 导出源。首次启动使用唯一的短 `BATCH`，
恢复时沿用同一批次。入口在进程内将输入根指向 CPU2 挂载，保持本机的调度和物理 UUID 锁目录。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
python -u -m MSTT.run_h1_layer --batch "$BATCH"
```

固定复用 `v1_timeeh1_20261226T1616_55ff3d21a` 的八套已发布 base_h1 视图和
5%–15% 的四个 T。按原交付索引和 CPU2 回执验收，不重新备数。两个区间、每个频率独立训练
`timee_forecast_h1_high703`、`timee_forecast_h1_low703`，5%–35% 还要训练
`timee_forecast_h1_direct`。三者整网前向并保存完整预测。H/L 在训练期道路分组的高/低半区
计算目标与选轮指标。每条件锁定主权重后，以五次验证采样分别标定高低半区两个流入系数。
验证回放通过后才允许读取对应的测试预测。四态共用各自半区系数，止于线性融合。

本机 `trafficflow/control/mstt_h1_layer1/<batch>/` 下的 `plan.json` 锁定输入、身份和路径。
先核对 `controller.json`、`dispatch.json`、`progress.json`、`attempts/` 和实际进程。
每个用卡进程继承共享物理锁。整批初始最多四卡，首次真实前向的用卡进程退出后解除上限。
若后续要求整批最多四卡，在同一批次执行
`python -u -m MSTT.run_h1_layer --batch "$BATCH" --limit-four`。
该命令仅为已有批次写入 `gpu_limit.json`。已启动的任务继续运行，占卡数降至四以下才补位。
这一上限独立于首批退出标记 `lifted`，同批重启仍有效。旧版存活控制器按主线程可用
逻辑 CPU 数除以 4 限流，需同时将该控制器主线程限制在原有范围内的 16 个逻辑 CPU。
检查失败日志、单独提交必要修复后，活跃控制器可通过同一命令附加 `--retry <失败尝试号>`
解除对应隔离。若已全部退出，重新执行上述命令。按原生检查点、选轮、发布和各阶段回执续跑。
已封存系数只读，禁止改动计划、删除共享锁或用新运行号补发布。

CPU2 暂存由 `task_runtime.task_dir("layer1_"+BATCH)` 定位，含 `logs/`、`inputs/`、
`models/`、`joint/`。训练单独以各自 run_id 暂存、发布、原位校验。输入验收与单模审计
分别位于对应实验的 `audit/mstt_h1_layer1_data/`、`audit/mstt_h1_layer1_native/`。
联合原件位于结果根的 `audits/mstt_h1_layer1/<batch>/products/report/all/v1/`。
核对 `complete.json`、回执、索引和 `analysis/mstt_h1_layer1/report/<batch>/v1/REPORT.md`。
控制器不提交，复审后仅单独提交本批 Markdown 交付。

### GPU4 完整 four 后接 JointHour 单步预测

从本工作树运行 `python -u -m MSTT.four_forecast --batch "$BATCH"`，恢复沿用同一批次号。
按 GPU4 规范设置 `TRAFFICFLOW_CODE_ROOT` 及已核实的 `TRAFFICFLOW_CPU2_MOUNT_SOURCE`。
控制器和子进程校验挂载，将数据根限定在 CPU2，保留本机调度目录及共用的物理 UUID 锁。
`control/mstt_four_h1/<批次>/` 下的 plan、dispatch、progress 和 complete 分别记录冻结方案、
跨阶段持久预留及退出、当前进度和整批验收。全程最多同时占用四张物理卡。优先空卡，
具备同型峰值证据后才允许稳定共卡，锁前、锁内、子进程与实际运行期均核对设备。
原件及过程日志在 CPU2，批次暂存任务号为 `four_<批次>`，单项训练为 `<批次>_<频率>`。

仅对 p5_p15 四频按 reconstruction_history 复用 16 个角色，在每日 277 窗上标定、封存与验证回放。
上游开放只授权部署。将原尺度最终双路修正四态按日存入
`training_data_3s/forecast_h1/paired_h1/v1_four_<批次>/<数据集>/<划分>/`，同时保留配对索引与来源。
目标槽 23 至 287 取前 12 个 Q，原 base_h1 的第 u−12 行提供标签，每日 265 窗。
四通道按共享目标尺度标准化，使用实际历史槽的 TOD 和 JointHour。
每频独立新训一个 All2All 的 `timee_forecast_h1_from_four`，100 轮，保留原生监督与监控。
双权重锁定并回放成功后才开放本频测试数据。主轮逐点对照直接预测与第一层融合的同目标槽。
单项结果沿用规范实验目录，联合交付在 `audits/mstt_four_h1/<批次>/`，报告在
`analysis/mstt_four_h1/report/<批次>/v1/REPORT.md`。恢复时按已验证的日块、选轮、开放、
发布和审计标记衔接，失败证据留在批次暂存目录。

### 六通道 STAEformer 与完整 four 接 TimeE 的 H1 同窗复算

`MSTT.h1_same_window` 在 GPU4 只用 CPU，固定读取两批 v1 主轮的已发布测试预测。
仅比较四频 p5_p15。先核对各自原分数，再逐日按目标槽 23–287、真实日期、车辆采样、
原行号和道路顺序核对四态真值。每采样全网计分，同号采样跨频等权，五次采样报告样本标准差。
来源提交、批次和主轮见 [固定清单](h1_same_window/__init__.py)。

获得执行授权并核实本机 CPU2 的实际 NFS 导出后，在预测工作树中设置代码根、
`TRAFFICFLOW_CPU2_OUTPUT_ROOT` 与 `TRAFFICFLOW_CPU2_MOUNT_SOURCE`。使用唯一的 `sb265_` 批次号。
启动和恢复均用 `CUDA_VISIBLE_DEVICES="" python -u -m MSTT.h1_same_window --batch "$BATCH"`。
本机 `trafficflow/control/mstt_h1_same_window/<批次>/` 保存进程记录和验收回执。
CPU2 上的 `task_runtime.task_dir(BATCH)` 保存 plan.json、run.log、逐对恢复记录和封存清单。
恢复先核对来源和已有分数摘要，封存后只补交付。联合原件归档至结果根的
`audits/mstt_h1_same_window/<批次>/products/report/all/v1/`，报告位于
`analysis/mstt_h1_same_window/report/<批次>/v1/REPORT.md`。审读后另行本地提交报告和本批索引。

### GPU4 四频下游 H1 对照

在预测工作树按根目录规范核实 CPU2 输出根和实际 NFS 导出，设置
`TRAFFICFLOW_CPU2_OUTPUT_ROOT`、`TRAFFICFLOW_CPU2_MOUNT_SOURCE` 和当前工作树代码根。
授权后用 `python -u -m MSTT.downstream_h1 --batch "$BATCH"` 启动或恢复，批次须以
`down265_` 开头。控制目录为本机 `trafficflow/control/mstt_downstream_h1/<批次>/`。
先核对 controller、dispatch、progress 和 PID。控制器独占，子进程继承任务锁与物理 UUID 锁。
整批任何时候最多四卡，缺相同输入形状与计算阶段的峰值证据先用空卡。
调度器自动恢复退让。实际故障保留日志和检查点，排查并提交修复后原命令附加
`--retry <尝试号> ...` 登记恢复，若控制器已经退出再运行原命令。不会自动提交或推送。

CPU2 的 `task_runtime.task_dir(BATCH)` 保存冻结 plan、原始观测紧凑暂存、日志和各阶段审计。
仅 p5_p15，四频每频六项。STID 接 O4、O6 和冻结 Q，STAEformer 与 TimeE 高低专家接 Q。
STAEformer 保持原 H1 优化和批量，训练时只对空间注意力块做保留随机状态的激活重计算。
日内目标槽 23–287，训练 5300 窗，验证及测试每采样 1060 和 1325 窗。周内索引用源日索引
模 7。STID 的 TOD 查历史末槽，时间通道与整数索引独立校验。单模双选轮与验证回放先于
测试开放。上游原始发布凭证与消费者开放记录分存。四态全网 B 复用原主轮，专家在全网
前向后仅按各自 703 条道路监督。五采样验证汇集后每半拟合一个流入系数，四态共用。
融合测试只读回放通过的固定系数。复核 S 的原 276 窗再逐日对齐，A/P/B 使用旧 265 窗联合原件。
主结果在 `audits/mstt_downstream_h1/<批次>/products/report/all/v1/`，单模审计在各实验
`audit/mstt_downstream_h1_native/<批次>/v1/`。完成后复核 complete.json、报告与实验索引。
