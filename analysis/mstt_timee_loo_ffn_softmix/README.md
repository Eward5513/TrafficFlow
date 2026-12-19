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
按最大评估集 5 天且双最佳不同估算，临时空间预留约 63 GiB，另计 mapped 缓存；
工作树和 Git 对象合计预留约 38 GiB。实际取样本清单与空间检查结果。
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
分别对应 MSTT README 表中的 F1 至 F4。zero_ratio 按全训练期原始序列每日 288 时隙计算。
zero_bin 依次为低于 90%、[90%,99%)、[99%,100%)、100%。
各 split 的 windows.csv 按 sample_index 给出自然日、目标 slot、星期与官方 arranged_rest。
slot 每单位 5 分钟。日型 1 为休息日。weekday 不能用作日期。
main 为验证 inflow 最佳，loss 为不同轮的联合目标最佳。winners.json 包含轮次和权重 SHA。
同轮核对权重后复用。baseline.json 给出唯一真实 E 来源或不配对的原因。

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
- seeds、paired、daily 和 intervention 表按窗口道路点加权，主表再等权平均各采样种子，
  sd 使用样本标准差。drop_min/max 为逐一剔除日期后种子均值的范围，reversal 记录反向。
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
