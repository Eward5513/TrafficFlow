# GPU1 四专家学习融合审计与字段字典

在 GPU1 的 exp/mstt-functional-routing 工作树根目录激活 trafficflow，继承本机 TrafficFlow 输入、输出、临时根和 CUDA 可见范围。依赖原 MSTT 训练环境、Linux 共享锁、taskset、nvidia-smi、Git 本地提交身份和可写的 CPU2 NFS。正常启动一次即可。

```bash
export TRAFFICFLOW_CODE_ROOT="$(pwd -P)"
unset MSTT_AFR_DIRECT
python MSTT/run_timee_loo_ffn_softmix.py start
```

前台持续到产物本地提交。可选查询为 `python MSTT/run_timee_loo_ffn_softmix.py status`。
控制目录在 `$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_road4_loo_ffn_softmix_v1/`。
state.json 记录 stage、jobs、日志、GPU 和 CPU 并发、报告路径、归档回执和提交 SHA。
训练阶段保留原 resume。后处理失败检查阶段、路径与日志，不自动重复训练或审计。

仅当四项已发布、验证回放全部完成、`validation_statistics` 在日块统计时报错且尚未开始跨日归并时，
可在同一环境运行 `python MSTT/run_timee_loo_ffn_softmix.py resume-audit`。
控制器复核任务身份、挂载、路网、最佳权重和批次，沿用原 run ID、训练统计与验证回放。
已写完 day.json 且日表齐全的日期直接复用。其余日期从原临时日块重算，
已有日表逐字节核对，已有点分片逐数组核对，冲突即停。验证建议冻结后才进入测试回放。
manifest.json 的 audit_restarts 记录中断原因、原代码版本与重启时间，
cpu.validation 的 reused_days 记录已完成日块数，计时从恢复统计开始。

审计产物按频率分别提交主最佳验证和测试明细，其余表、报告与清单最后提交。
每次提交的 Git blob 原始字节合计最多 1,800,000,000，超出时按路径顺序继续分批。
state.json 中 artifact_commits 逐次记录 SHA、组别、文件数和字节数，artifact_commit 保留末次 SHA。
若在 audit_commit 阶段中断且 shards.json 已生成，确认原进程已退出后，
使用 `python MSTT/run_timee_loo_ffn_softmix.py resume-delivery`。
该命令只核对原批次的归档记录、分片清单、文件摘要与 Git 状态，继续本地分批提交。
manifest.json 的 code 保留生成审计结果的版本，state.json 的 delivery_revision 记录交付起点。

## 存储与规模

正式训练目录由 task_runtime 按原路径发布。CPU2 根沿用 MSTT.afr_runtime 中已配置的 TARGET，
根据 /proc/self/mounts 复核 SOURCE、CPU2、nfs4、读写模式、设备与权限。
源在同一位置时做原位核验。若输出根不同，要求有 rsync，目标已存在时仅接受完整一致的目录。
从输出根起保留 xuancheng26/training_results_3s/datasets 下的完整层级。
控制日志和发布状态另存同一训练结果根的 operations/实验号/run_id。
receipts/run_id.json 记录源、目标、时间和逐文件校验。归档和发布分别计数。

按每日 277 窗、训练 20 日、评估 9 日估计，主模型共约 1.01 亿窗口道路对。
四份训练结果各预算 11 GiB，新增 440 份模型原始张量合计约 1.4 GiB。
每张空闲可见卡一个进程，沿用 UUID 锁、14 GiB 加余量、主存 16 GiB 和线程上限。
参考阶段仅在训练输入上额外运行嵌入、T/S 和路由器以获得静态均值。
按 split 生成临时日块到临时根 trafficflow/tasks/audit_批次名，单块归并成功后释放。
CPU 池按 affinity、配额、当前空闲和最大日块字节估算，每进程一个算子线程。
启动前的 capacity_start 和四项发布后的 capacity_audit 都按实际设备号分账。
分别累计各设备在训练、审计、交付期间的新增字节，取该设备峰值和自身 free 比较。
目录未创建时取最近已存在祖先。Git 对象库由 Git 解析，允许与工作树分盘。
样本数来自四份 split 清单，复核时与发布元数据逐一比对。空间估计如下。

- mapped 依训练 42、评估 42–46 的缓存指纹去重。有效清单对应数组字节记 existing_mapped，
  已反映在剩余空间内。pending_mapped 按 12×6 输入和 4 输出各两份 float32、
  三个 int64 索引与文件头估计。待建时训练阶段另计原 20 GiB 余量。
- 未发布任务分别在临时根和正式根计每项 11 GiB。正式根与核实的 CPU2 根一致时原位核验，
  其他情况另计四份归档。GPU1 本机配置的 NFS 来源、目标与 MSTT.afr_runtime 的约定一致，
  仍由启动及归档时的实际挂载、设备和写权限决定能否执行。
- 日块按四频同一划分合计窗口数乘 1406，训练乘 1，评估按双最佳异轮乘 10，
  取最大划分每点 800 字节再加 4 GiB。工作树与 Git 对象各按四频验证和测试
  主最佳全部五种子窗口道路点每点 240 字节再加 3 GiB。空间预算不触发清盘。

resources/*.json、day.json、manifest.json 和控制状态记录计时、点数、吞吐、峰值及大小。

## 目录及读取

产物位于 analysis/mstt_timee_loo_ffn_softmix/report/首个任务的run_id/。
REPORT.md 与 main.csv 是四频主表，频率目录含 VALIDATION.md 与 REPORT.md。
frozen.json 固化验证建议及干预参数。manifest.json、qc.json、shards.json 记录来源、
选择、覆盖、误差与归档。分片清单不含自身，按路径排序，列字节数、SHA-256、NPZ 字段与样本范围。
每个文件上限 90,000,000 字节。CSV 超过六万行续写 _001 等，均有同一表头。
NPZ 为独立无损块，按日期清单及块首样本顺序沿第 0 轴连接，无需拼接压缩字节。

每频率的 network.npz 中 road_id 保留字符串，cls 为 0 至 3，decile 为 1 至 10，
eligible[road] 是三个有效专家按原编号升序排列。审计使用从 0 开始的 F0 至 F3，
Fe 禁用于同号类 e，F3 在类 3 没有合格机会。zero_ratio 按全训练期原始序列每日 288 时隙计算。
zero_bin 依次为低于 90%、[90%,99%)、[99%,100%)、100%。
各 split 的 windows.csv 按 sample_index 给出自然日、目标 slot、星期与官方 arranged_rest。
slot 每单位 5 分钟。日型 1 为休息日。weekday 不能用作日期。
main 为验证 inflow 最佳，loss 为不同轮的联合目标最佳。winners.json 包含轮次和权重 SHA。
同轮核对快照张量后复用 main。异轮分别用训练输入建立参考，分别回放验证和测试。
完整训练回放、面板归因与主建议以 main 为准。测试无梯度。

baseline.json 的 searched 从本次正式路径保留至 observation_key，换为母体实验号和 seed_42，
在输出根及已核实的 CPU2 根查找。相同根只查一次。核对实验和 run 身份、完成状态、
数据与图摘要、频率、采样与模型种子、schedule、日历和日型、划分与样本数、归一化、
任务、预测目标及选模。相同 run 的配置、元数据、主最佳、历史、两套指标及十份预测的
SHA-256 须一致。多 run 或镜像冲突不按时间取舍。excluded、conflicts、reason 记录原因。
各划分回放再核对 E 预测和指标摘要、窗口键、真值、逐种子 inflow MAE 与种子均值。
有任一评估种子未配对则该划分不汇总 E，见 replay.json 的 E_issue。无唯一可比 E
时保留本模型内部对照，不补训。验证冻结前只为完整性和镜像身份检查测试文件。

以下读取示例中 root 为上述批次目录的 Path，sample_index、road_id 和 date 为查询键。

```python
import numpy as np
freq = root / "1h"
with np.load(freq / "network.npz", allow_pickle=False) as net:
    road = np.flatnonzero(net["road_id"] == road_id).item()
    experts = net["eligible"][road]
for part in sorted((freq / "main/validation/42" / date).glob("points_*.npz")):
    with np.load(part, allow_pickle=False) as z:
        hit = np.flatnonzero(z["sample"] == sample_index)
        if hit.size:
            ix = (hit.item(), road)
            print(experts, z["w"][ix], z["single"][ix], z["learned"][ix], z["y"][ix])
```

- 每个 main/{validation,test}/采样种子/日期/points_*.npz 以窗口、道路为前两轴。
  sample、slot 只有窗口轴。y 为真值 inflow，obs 末轴为当前观测 inflow 和速度观测计数。
  w、single_raw、single、remove、boost10、boost25 的末轴对应 eligible。
  raw、learned 分别是学习融合投影前、后 inflow。equal、class、road、schedule 为等权、
  类常数、路常数、路×小时×日型静态。outside 是被排除专家的外推，E 可缺。
  所有预测用物理量纲。每个方案重新投影混合末步特征与原始预测。删除用另两支 logits
  重新 softmax。增强为原权重向单支移动 10% 和 25%。参考文件 counts 以 24×日型+小时索引，
  缺格回退路均值。fixed.json 为训练集同类平均单支 I 最小的候选位置，并列取靠前者。
- I 为最终 inflow 绝对误差，J 为最终四状态平均绝对误差加投影前四状态平均绝对误差的 0.5 倍。
  gJ、gI 为局部权重导数，D 减去加权均值，S 为 wD。只在 train 和 validation 计算。
  折点取框架子梯度，绝对值不超过 1e-7 单列，符号冲突仅统计双方都可判的 D。
  负 D 表示沿该方向微增可能有利。分位数在日格内计算。目标敏感度不能代表参数梯度。
- metrics、experts、pairs、ranking、common、effective 和 cases 均为单日表，路径含种子。
  n 为点数，windows、roads 为不同窗口和道路数，非有限回放直接停止。group 为分组轴，
  road_bits、window_bits 是按路网或日内窗口顺序用 numpy.packbits 默认大端位序打包的十六进制支持集，
  跨日和跨种子取并集去重。日期间的窗口分别计数，跨种子的点数分别计数。
  level 为编号。观测 inflow 与计数各分 0、1、2–4、5–9、≥10。true_zero 单列真值。
  period 按 0、6、10、16、20、24 点切分。cls_ 交叉以类号乘 10 加第二编号，
  decile 和 zero_bin 交叉用乘 100。weight 为类号乘 100 加从 0 开始的权重箱编号。
  权重边界见 manifest，左闭右开，最后含 1，零为首箱子集。
  abs_sum、signed_sum 为绝对误差和与预测减真值之和。benefit、harm、net 为正改善、
  损害绝对量与净改善。learned_gain 和 single 差为对照减学习，remove 为移除减学习，
  boost 为学习减增强。pairs 左支收益为右误差减左误差，仅同一类内的共同支持。
  common 的 under、over、inside 互斥，其余标签可重叠，贡献分母为当前组全部点。
  ranking 对权重与最优误差并列均平分，差距权重为第二与第一误差之差。
  cases 选等权减学习 I 在当日 10%、50%、90% 分位最近点，平局按窗口、道路先后。
  cases.csv 的 road_id 为路网字符串编号，road 为道路静态权重方案的投影后 inflow 预测。
- seeds 按种子内窗口道路点加权，paired 主表再等权平均有支持的采样种子。
  mean 是 learned_I_gain，sd、improved_seeds、improved_days、drop_min/max 和 reversal
  仅针对该项。daily 列全体共同窗口的逐日方案对照。干预分箱分母见下文。
  stability 的 seed_sd 先固定日期、时隙和道路，五种子算样本标准差，另存逐点均值与离散度。
  road_sd 和 between_days 在每个同路小时先平均种子和时隙，再分别跨路或同日型跨日计算。
  日数不足两天留空。跨种子波动只反映同一次训练的采样差异。
- 训练结果 monitoring/softmix_v2/manifest.json 定义在线数组列。epoch_index、step_index、
  global_step 从 0 开始，epoch_no 从 1 开始，offsets 切出真实样本。usage 表 N 是合格点数，
  M 是权重和，R=3M/N，ESS=M²/Σw² 只反映集中度。屏蔽格不进入尾部。均分全局份额为
  (985,1124,1125,984)/4218。learning、online/steps 与 updates 由步键关联，梯度在裁剪前，
  参数变化为实际更新的范数。初值零时相对量留空。movement 的 epoch 位移相对上一轮，
  首轮 step 位移相对初始化。panel 与 panel_curve 的固定面板关闭 dropout。
- structural 只验单窗口掩码。gradient 与 conflict 在训练集固定日期时段逐窗求导。
  l2 用全网分母，internal_l2 换算为类内均值。high_I 使用高类内部平均，near_zero_J
  为训练全量零比例至少 90% 的道路。retained_classes 为类别梯度和范数除以各范数之和。
  只在同一组参数比较方向，缺失和零向量不参与余弦。period 表对窗口等权。

## 干预收益与支持

各频率、角色、划分独立统计。键为 group、level、expert，日期和种子按下表展开。
all 合并该专家允许的三个类，cls 只取本类。low 使用同专家同类 weight 的前三个互斥箱
[0,0.001)、[0.001,0.01)、[0.01,0.05)，按日、种子累加 n 和原始和，保留原细箱。
cls_period、cls_rest 取类内时段或日型的全部合格位置，不借用低权重子集的结论。

| 表 | 行与分母 |
|---|---|
| 日目录 experts.csv | 每个格的有效点数 n，逐点正改善、损害绝对值、带符号改善分别求和为 *_benefit、*_harm、*_net |
| intervention_day_seed.csv | 每日每个预期种子，净量和除以该日该种子 n。无点时 n=0，估计空白 |
| intervention_seeds.csv | 每个预期种子跨日净量和除以该种子跨日 n，日期不等权 |
| intervention_daily.csv | 每个有效日，先按当日种子内 n 合并，再等权平均有支持种子。*_drop 为删去该日后的重估 |
| intervention.csv | 每个格按种子全期估计等权平均。remove、boost10、boost25 的 I、J 六列是报告和建议唯一使用的干预主估计 |

六项各有 *_sd（有效种子的样本标准差）、*_improved_seeds 和 *_improved_days（严格正值数）。
expected_seeds 为训练 1 或评估 5，seeds 为有效数。partial、missing_seeds、partial_dates
记录不足及缺失身份。只有一个种子时 sd 留空。低权重零支持仍保留 n=0 行和缺失种子，
均值、比率及删日范围留空。pooled_*_benefit、pooled_*_harm、pooled_*_net 只列总量。
M、R、ESS 使用全部合格点的权重和、点数与平方和，不按种子平均。ESS_fraction 分母是 n。

dates 只计有点的日期。*_joint_dates、*_joint_days 取同一动作 I 与 J 当日均正的交集，
*_counter_dates 是其余有效日。删日对各种子从剩余净量和与点数重算。少了种子则
drop_comparable 为假，drop_missing_seeds 列缺失，排除在 comparable 次数和 *_drop_min/max 外。
incomparable_dates 记录排除日。*_reversal 仅在可比删日与全期主估计异号时为真，
全部可比且都未反向才为假。单日删后无支持，范围和反转均留空。

纸面例中，五种子点数为 1000、10、10、10、10，首支收益 +0.01，另四支各 −0.02。
按点合并为 (10−0.8)/1040 ≈ +0.008846，主估计为 (0.01−0.08)/5 = −0.014。
四日中若 I 仅前两日改善、J 仅后两日改善，则联合改善为 0/4，即使总体均正也不触发。

## 梯度、时间与验证冻结

- gradient.csv 以频率、epoch、训练日期、seed、sample_index、loss_class、group 配对。
  限定数字类 J 与允许 FFN。重复或缺键停止，参数不齐的窗口计缺失。gradient_pairs.csv
  的 expected、paired、missing 为各轮各类各专家窗口数。两侧 L2、equal_minus_learned、
  equal_stronger 都在同一批完整有限对上按窗等权。真实零保留。learned_over_equal
  在等权零时留空，另列 learned_zero、equal_zero、ratio_n。各类范数均值不能替代
  实际整支梯度。retained_classes 的分子先逐窗对同组参数的类别向量求和再求范数。
- high_I 和可重叠的 near_zero_J 不进入上述配对。target_conflicts.csv 以高类 I 对类 0
  或近零 J，按轮、T、S、head、router、共同允许 FFN 分列。cosine_n 是完整且两向量
  非零的可判窗数，也是 negative 的分母。zero_count、missing_count 分列其余窗口。
- timeline.csv 以 epoch 和专家对齐 usage 与 learning。online/steps 的 missing 为该步该组
  缺失参数数。真实梯度取完整有限的裁剪前步均值，更新取 sampled 步变化均值，lr 为步均值。
  两个 mean_ratio 分母是同轮另三支均值，缺项或零分母留空。组统计对类共享。
  decision.json 中 early 取前五轮截至主最佳，late 取截至主最佳的末二十轮并剔除前五轮，
  各量按有值轮等权并附轮数。两个阶段缺任一量则不判断共同回落。
- panel_curve.csv 依 init、首轮九个采样更新、逐轮末排序。类内 R 和候选极差按固定窗口
  等权，低权重增益按低权重点数加权。训练面板记录投影后极差均值首次达到 1e-5 和
  R 首次低于 0.15 的顺序、分化前与全程最长连续低使用点数。未分化或同点首次出现
  只作描述。仅在 init 和首轮九步内连续至少两个观测点低使用先于分化时保留早期假说。
  快照间隔不同。
- DI、DJ、SI、SJ 的 *_negative、*_abs、*_near 分别为小于 −1e-7 的比例、绝对均值、
  绝对值不超过 1e-7 的比例，种子内用全格 n，再按有支持种子等权。*_defined 是超出近零带
  的点数。conflict 分母 sign_n 是两种 D 同时可判点数。按目标用 *_favorable_n 统计 D 有利点，
  其中 S 近零的点数为 *_weak_favorable_n，该条件比例和 S 绝对均值均以有利点为分母。
  both_weak_favorable_n 要求双目标同点成立。各增强 *_weak_joint_n 还要求同点双目标
  有限增强均改善，*_weak_dates 为这些点出现的日期。计数和条件比使用合并点，零分母留空。

验证先列四支的全体机会、12 个允许组合、低权重与场景。跨日收益要求种子完整、
有效日均完整且删日均可比、同一强度至少两日联合改善、I 和 J 的主估计及删日下界都为正。
单一休息日无法满足。仅时段或日型有支持时提出条件性假设。受抑线索还需主最佳时
同类 R 连续至少两轮低使用，早晚 R、梯度、更新及两项同轮相对量都下降，主最佳配对
完整且等权 J 范数均值更大，低权重格两种 D 均值为负，并有至少两个联合改善日也出现
同点双目标有利、弱信号且增强双正。列出连续量与反例，单支线索不推广为全局下限。
全模型另看等权与道路静态对照、I 和 J 方向及投影前后差异。decision.json 保存逐格
触发项和原因，VALIDATION.md 和 frozen.json 在测试回放前写入。测试仅对低权重和验证触发的
条件性场景补充逐格对照与反例，
不改建议。每频率仅一次训练，回放不能证明增加惩罚后重训的效果。

## 偏差归因和重组核验

主最佳各划分 bias.csv 从日表 common 的 cls 或 cls_zero_bin 归并，按全部、四类和四个
零比例箱分开，raw 与 final 分开。三候选均低于真值为 under，均高于为 over，含边界为 inside。
三组 n 之和必须为 total。fraction=n/total，学习融合 inflow 的 mae 和 bias 分别以
abs_sum 和 signed_sum 除以 n，error_share=abs_sum/total_abs，分母只用三组绝对误差和。
无点或零误差分母对应项留空。tiny、equal、exact、outside 分别为极差小于 1e-5、
候选相等、任一命中、融合越界，均为可重叠附加标签。

关闭 dropout，在同批次核对有效编号升序、每路三个槽位各写一次。用 c.mix(c.w) 重组
原预测和特征并重新投影。replay.json 的 reassembly 与 panel_qc.json 记录来源、点数、
槽位数、投影前后四物理通道最大绝对差及样本道路位置、I 和 J 全部窗口道路平均值之差的绝对值。
分别沿用 2e-4 和 2e-5 容差，异常停止归因。原始路径对正式预测的独立核对保留。
qc.json 汇集各频率、角色、划分、种子的回放及面板核对。
