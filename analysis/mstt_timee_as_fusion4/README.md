# CPU2 低半收缩与四频融合审计 v2

本入口仅读取既有训练、回放和历史先验。在 CPU2 的 exp/mstt-functional-routing 工作树，
先按[交付说明](../EXPERIMENT_DELIVERY.md)核对分支、远端基线、本机四根和资源。
核对本机 TMP 下的 trafficflow/control/mstt_timee_as_fusion4，确认无同批控制器。
使用本机 TrafficFlow 环境，在实现已提交的工作树中，为同一批次固定以下变量。
BASE、INITIAL 分别是核对过的远端和本地起始提交。BATCH 和 GEN 为本次指定的唯一标识。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TRAFFICFLOW_BATCH_ID="$BATCH"
export CONTROL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_timee_as_fusion4/$BATCH"
export BASE INITIAL BATCH GEN
mkdir -p "$CONTROL"
tmux -L as-fusion4 new-session -d -s audit 'python -B -u -m analysis.mstt_timee_as_fusion4.run start --batch "$BATCH" --generation "$GEN" --baseline "$BASE" --initial "$INITIAL" > "$CONTROL/start.log" 2>&1'
```

控制目录中 batch.json 绑定环境、执行版本和代次。status.json 记录心跳、PID、启动时钟、阶段与 I/O。
attempts 下每次保留命令、进度、故障与终态。先核对锁、PID、日志和 receipts，再决定是否恢复。
同一时刻仅一个写者。已验收的代次按清单回读，未发布阶段按分频完整清单续接。
修复后只有确认既有证据仍适用才传 `--compatible-from <batch.json 的 code>`。
科学输入或实现失效时保留全部旧证据，以关联的新标识从失效点重新核验、封存并披露测试暴露。

```bash
python -B -u -m analysis.mstt_timee_as_fusion4.run resume --batch "$BATCH"
python -B -u -m analysis.mstt_timee_as_fusion4.run draft --batch "$BATCH"
python -B -u -m analysis.mstt_timee_as_fusion4.run deliver --batch "$BATCH"
python -B -u -m analysis.mstt_timee_as_fusion4.run confirm --batch "$BATCH"
```

start 或 resume 自动运行至外部草稿。只需补制表时用 draft。
审读 narratives/draft，并把基于原件的五份中文结论写入 narratives/reviewed 的
all.md、30min.md、1h.md、2h.md、day.md。deliver 比较草稿与验收原件，合并正文和本批索引。
人工精确提交五份报告及本批索引后，在该提交执行 confirm，检查 delivery.json。
本模块不调用旧控制器、不提交或推送。无训练、模型前向或 GPU 阶段。

## 证据与解读

CPU2 正式根下 `xuancheng26/training_results_3s/audits/mstt_timee_as_fusion4/<批次>/products/report/all/`
下按 GEN 加后缀分五代。分频结果保存在代次的频率子目录。
manifest.json 的 runs 连接真实训练路径和 registry/experiment_delivery/objects 下的 verified.json。
未变输入按来源回执、完整清单和摘要引用。members.json 覆盖该频率其余全部文件。
原位验收核对完整目录，再核对外部回执。计算阶段在同盘 .audit-work 下独立暂存并原子改名。

* sources 锁定 E、冻结单支 A、从头 High703 S，主 E 锚定旧 Low703 回放的 E。
  network.npz 按原路序保存字符串 ID、类、分位及索引。日片的样本号为划分内日期序号乘 277 加片序。
* direct 只用验证，复用已有 C++ 一维 LAD 内核。每频六个范围各做完整和四个同步留日解。
  直接解全批锁定前不引入逐点历史量。
* seal 读取锁定先验，只在 C0、C1 各自 X=0 上拟合两个保留比例。方向为 −BK，解 γ 后返回 1−γ。
  N、R2 不接收 A 或 Y。全验证、折外评分完毕才写 freeze.json，回读并生成本批 opening.json。
* score 开放后只用完整解。每块的 p 按 protocol.METHODS 排列连续流入，mask 为 R2 触发条件，
  shrink 为 NK 减 R2K。A2、C4、D0 另外保存 final/raw 四状态。B3 取 C4 低半及 A2 高半，
  N 取 E 低半及 A2 高半，R2 直接同 N。修正、收缩、最终下界仅替换 final 流入。
* full、oof、test 表前两轴为日、抽样。mae 为路径 × 连续/下界。sums 追加 cells 和 fields，
  记录点数与各项和。gains 为配对 × 连续/下界 × 切片 × 获益数、损害数、正负贡献原和。
  qsum 为直接路径 × 切片的缩步绝对误差和。residual 为守恒残差绝对最大值。
  roads、hours 首轴区分全网、大观测 C3，下一轴为计数和各路径绝对误差和。
  tails 按路径、口径、全网/C0漏观/C1漏观/C3大观测、P90/P99 排列。
  pairs 表用频率、日、抽样、配对、口径顺序，聚合时去除相应轴。
* review 从正式训练预测和主 E 回放重新读取，以稳定排序下/上加权中位数及等价凸组合复算，
  验证旧 A2、N、单侧恒等式和点、块、切片、下界、删日删频配对。
  acceptance.json 汇总验收。完整协议、分母和容差分别见 protocol.py 与本批 freeze.json。
