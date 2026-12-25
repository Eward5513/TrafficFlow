# GPU1 四频融合的冻结、联合、逐层与直接求解对照

[批次配置](../../MSTT/configs/timee_fjs.json)登记了旧批次回执、方法、验证规则和对照。
[单一入口](../../MSTT/run_timee_fjs.py)只服务于这个独立批次。计划如下。

1. 30min、1h、2h、day 各核验 T、R、H、L 原始主轮、配置、轴和旧回放。训练用旧 initial，
   验证用旧 A 第零轮。原始 R 的扰动面板和父代正式验证预测共同复核。旧 A 主轮仅作历史对照。
2. 每频通过后，J1、J2、J3 各一个 GPU 工作者，F1、F2、F3 各从 CPU 缓存起步。
   1 固定等权，2 联合更新四标量，3 先按 P 选主轮，再从中性 K、λ 开始按 Q 选轮。
   J3 在 GPU 重放第一层的同轮专家与 α 后交给 CPU。所有标量由 Adam 每逻辑批更新一次。
   J 的 H、L 分别对自己的 703 路按全网分母反传。T、R 全程只读。
3. 每阶段 10 轮，各 347 步，首轮探针只观察。12 个 GPU 专家阶段和 20 个 CPU 标量阶段
   组成 24 个运行。每项经完整性约束单独发布，CPU2 原位逐文件核验，随后独立复核验证轨迹。
4. 同期在训练、验证、四个同步留日划分拟合 S1、S2、S3。S1 等权，S2 分半有界中位数后
   做二元标定，S3 以六顶点凸包求四参数解。二元 gap 至多 1e−10，四参数至多 1e−8。
   每频验收主解和折外解，另检 F3 真实锁定 P 的第二层。四频等权连续 Q 排名，S_val 分列。
5. 统一封存并回读开启回执后，才解读旧 origin 和 A 测试数据，按主轮推理 12 套新专家。
   按原始轴独立复算，报告未约束 Q、低半零观测时乘一次旧系数的 R2 和各自下界。
   每频归档原件、配对和探针，联合汇总后审阅中文结论。

## 已授权的 GPU1 操作

先核对远端、工作树和前批，确认 CPU2 正式导出、锁、容量及设备授权。启动环境如下。
BASE 和 TRAFFICFLOW_CPU2_MOUNT_SOURCE 分别来自已核实的分支基线和挂载。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export CTL="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/timee_fjs_gpu1_v1"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset TRAFFICFLOW_BATCH_ID TRAFFICFLOW_RESULT_REL TRAFFICFLOW_AUDIT_GENERATION TRAFFICFLOW_AUDIT_SOURCES TRAFFICFLOW_EVIDENCE_MAP MSTT_AFR_DIRECT
mkdir -p "$CTL"
tmux -L tf-fjs new-session -d -s fjs 'python -B -u -m MSTT.run_timee_fjs start --baseline "$BASE" > "$CTL/start.log" 2>&1'
```

全程使用 GPU1 授权且可见的全部空卡，独占 UUID 锁，首退不改变策略。控制器只枚举设备。
按 state.json、进程启动时钟、device、exits 和任务目录的 telemetry.jsonl、logs 核对进度。
确认控制器已退出后，同环境使用 `python -B -u -m MSTT.run_timee_fjs resume`。
兼容修复需先审阅并提交，再传 `--compatible-from` 和上次执行 SHA。沿用已发布结果、已完成的
阶段与独立快照，按依赖恢复。每个单实验原件在对应实验的 training 和 audit 下，公共清单、
直接解、封存和配对原件在 CPU2 的 audits/mstt_timee_fjs 下。报告在 report/批次号/ 下。
审读后在批次任务目录写含批次号的 reviewed.md。关闭 CUDA，执行
`python -B -m MSTT.run_timee_fjs deliver`，核对报告与本批索引并单独本地提交，
再用 `python -B -m MSTT.run_timee_fjs confirm` 核对提交内容和 CPU2。入口不会自行推送。
