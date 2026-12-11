# Adaptive0 NID 四频道路硬分类审计

默认审计 ID 为 `gpu1-adaptive0-nid-four-frequency`，频率为 30min、1h、2h、day。主输入是四个已完成的 `state_aux_gate_tod8_jointhour8_adaptive0_pretrain`。每个 run 使用 `best_checkpoint.pt` 的 1406×16 NID，`best_by_loss_checkpoint.pt` 用于敏感性分析。所有 run 先通过 MSTT 的 `assess_run`，再核验实际图、节点轴、数据集、schedule、split、模型和采样种子。评估采样种子 42–46 与模型种子 42 分开记录。

两频历史报告位于 [report/gpu2-adaptive0-nid-30min-1h](report/gpu2-adaptive0-nid-30min-1h/REPORT.md)，原提交为 `80cca998f1c5393fb3ea4778101e15946fb5da38`。入口保护这个目录。使用其他 audit ID 仍可运行两频阶段。历史地图按节点顺序哈希校验、Hungarian 对齐后用于对照。

## GPU1 输入盘点与 CPU 命令

GPU1 的 `TRAFFICFLOW_DATA_ROOT` 当前为 `/data5/tzhang174/trafficflow-local/input/TrafficFlow`。该根下的 `xuancheng26/training_data_3s/{graph,shared,datasets}` 有图、节点索引、split 和四频数据集清单。CPU2 的结果源是 GPU1 上的只读挂载 `/mnt/cpu2Data/tzhang174/TrafficFlow`，也是当前 `TRAFFICFLOW_OUTPUT_ROOT`。按以下已发布路径读取即可，无需复制训练结果或修改历史配置。审计通过 `resolve_role_path` 把其他机器保存的输入路径映射到本地输入根。

已在归档中找到以下 run。主 run 和 E 四频都有五个验证预测 identity sidecar。FFN96 四频目录均有完成标记与最佳权重，历史预测没有该 sidecar。FFN64 同名目录均为失败记录。表内为目录与元数据盘点，运行阶段仍须通过身份和可比性核验。

| 频率 | Adaptive0 | E | 独立 NID FFN96 |
| --- | --- | --- | --- |
| 30min | 20261211T225222_42a57aa9 | 20261208T170949_d053eed0_e | 20261205T132407_79d142ac |
| 1h | 20261211T225222_4e6e2c79 | 20261208T170949_cb11c8bc_e | 20261205T132407_6481fd5d |
| 2h | 20261211T232456_9bf33036 | 20261208T170949_925ad5a3_e | 20261205T132407_50e1b32e |
| day | 20261211T232456_aeea23ba | 20261208T170949_c53c3cc0_e | 20261205T132407_bfa430ac |

```bash
cd /mnt/gpu2Data/tzhang174/worktrees/gpu1
export TRAFFICFLOW_CODE_ROOT="$PWD"
export TRAFFICFLOW_DATA_ROOT=/data5/tzhang174/trafficflow-local/input/TrafficFlow
export TRAFFICFLOW_OUTPUT_ROOT=/mnt/cpu2Data/tzhang174/TrafficFlow
export TRAFFICFLOW_TMP_ROOT=/data5/tzhang174/trafficflow-local/tmp

audit_module=analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run
audit_id=gpu1-adaptive0-nid-four-frequency
audit_cache="/tmp/trafficflow-audits-$(id -u)"
result_base="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/datasets"
audit_args=()
while read -r frequency primary e nid; do
  task_dir="$result_base/variable_${frequency}_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15"
  audit_args+=(
    --run "$frequency=$task_dir/state_aux_gate_tod8_jointhour8_adaptive0_pretrain/seed_42/$primary"
    --reference "e:$frequency=$task_dir/state_aux_gate_tod8_jointhour8_projected_all/seed_42/$e"
    --reference "nid_ffn96:$frequency=$task_dir/pretrain_road16_value32_tsf48_ffn96/seed_42/$nid"
  )
done <<'RUNS'
30min 20261211T225222_42a57aa9 20261208T170949_d053eed0_e 20261205T132407_79d142ac
1h 20261211T225222_4e6e2c79 20261208T170949_cb11c8bc_e 20261205T132407_6481fd5d
2h 20261211T232456_9bf33036 20261208T170949_925ad5a3_e 20261205T132407_50e1b32e
day 20261211T232456_aeea23ba 20261208T170949_c53c3cc0_e 20261205T132407_bfa430ac
RUNS

python -m "$audit_module" --audit-id "$audit_id" \
  --frequencies 30min,1h,2h,day --archive-root "$TRAFFICFLOW_OUTPUT_ROOT" \
  --cache-dir "$audit_cache" --workers 24 --threads 4 "${audit_args[@]}"
```

四频发现限定在显式 `--archive-root` 或 `TRAFFICFLOW_OUTPUT_ROOT`，按已发布的 dataset/task/observation/experiment/seed 目录定位。省略显式映射时，仅在匹配目录有唯一通过验收的 run 时选用。多个完整记录需要用 `--run` 或 `--reference` 指定。若在另一台机器上已有定向传输的归档镜像，将该镜像根传给 `--archive-root` 并调整显式路径。

GPU1 盘点时 CPU affinity 为 0–127。四频 CPU 默认 24 个分片 worker，每个 4 个算子线程，名义预算为 96 个算子线程。该预算只计 worker 的算子线程。入口在导入数值库前设置线程限制，spawn worker 继承这些值。若预算超过启动进程的 affinity，入口会提示显式调小 `--workers` 或 `--threads`。每个分片内的 20 个 draw 串行执行。四组来源（主 Adaptive0、E、独立 NID FFN96、Adaptive0 的 loss checkpoint）均有效时，共 480 个分片和 9600 次 KMeans，其中主实验有 120 个分片和 2400 次 KMeans。

重型缓存位于 `--cache-dir/<audit_id>`，默认四频使用 `TRAFFICFLOW_TMP_ROOT/trafficflow/audits/mstt_temporal_mix_e_adaptive0_nid_audit/<audit_id>`。失败后用相同参数恢复，分片依据 checkpoint、NID、算法、种子及产物哈希复用。共识缓存包含频率集合。通过 QC 后若要重做 CPU 审计，请换 audit ID。

## 可选 GPU replay

CPU QC 通过后，使用同一个审计 ID 和缓存。四频 replay 需要一次取得 4 张当前可见空卡的 UUID 锁，并在整体复查后一次派发，一频一卡。省略 `--gpus` 时从当前可见卡中按物理编号选择，`--gpus` 可进一步限制物理卡编号。四频模式固定 `--gpu-parallel 4`，不接受 `--gpu-wait`。GPU 阶段需要与训练一致且可写的 `TRAFFICFLOW_TMP_ROOT`，`--cache-dir` 仅指定审计计算缓存。卡号和实际状态写入 `coverage.json`，只有四频全部有效完成时返回 0。每频 worker 默认使用 4 个 CPU 算子线程，干预最多使用 128 个固定验证窗口。

```bash
python -m "$audit_module" --stage gpu --audit-id "$audit_id" \
  --frequencies 30min,1h,2h,day --cache-dir "$audit_cache" \
  --gpu-parallel 4 --gpu-windows 128 --threads 4
```

`TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_temporal_mix_e_adaptive0_nid_audit/STOP` 阻止后续派发，已派发的 worker 会收尾。若四张卡未锁齐或复查失败，本批不派发。单次启动失败会记录原因，已启动的 worker 继续收尾。历史非四频模式仍支持分批及显式等卡。

Replay 候选包含 raw K=4、row_l2 K=5，raw K=7 通过原筛查时加入，另保留排名靠前的最多两个互异候选。`--gpu-candidate raw:7` 可显式加候选。若已验收的 run 缺少审计所需的可读验证归档，可以加 `--recover-validation`，把通过相应 seed 原指标核对的预测写入本地缓存，然后用本批完成频率的恢复预测刷新验证误差表。若问题先导致 `assess_run` 不接受主 run，应先恢复 CPU2 上完整发布的原 run。GPU 执行冻结推理，类别来自 CPU 已核验的候选。

## 报告与选择

轻量产物位于 `analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report/<audit_id>/`。四频 QC 需要 4 个主 run、120 个完整主分片、每候选 6 个频率对和 30 个可加载地图。候选的 scope 为 `four_frequency_provisional`。原 K 筛选、排名和 Pareto 保留在 `provisional_recommendation.json`，其 `selected` 是暂定推荐或 null。

- `tables/partition_agreement.csv` 给出每候选的六对主频率 ARI/NMI。 `shared_embedding_candidates.csv` 还给出最差频率对、含 day 与其余频率对的平均 ARI、规模、道路稳定性、历史变类比例、流量与形状证据及配对误差覆盖。CSV 的 `legacy_screened_rank` 直接沿用原候选排名，JSON 的 `legacy_screened_priority` 列出原筛查和排名的前四项。报告同时展示 raw K=4、row_l2 K=5、raw K=7，供独立比较。附加证据用于解读候选，所缺的数值显示为 NA。与流量分位高度一致时，应收窄对超出流量规模规律的解读。候选资格仍由原筛查决定。
- `class_traffic_profiles.csv` 记录四状态的跨道路统计、静态网属性、早晚峰比和类内逐路归一化离散。 `class_diurnal_curves.csv` 保留 288-slot 流入原均值和归一化曲线。 `class_shape_pairs.csv` 比较不同类的归一化流入曲线，记录 Pearson、Spearman、形状 RMSE 和均流差。描述性标记使用两类均流差不超过较大值的 20%，且 07–09 时与 17–19 时的平均流量排序相反。零均流或缺日型单列。
- `two_vs_four_summary.csv`、`two_vs_four_contingency.csv`、`two_vs_four_class_changes.csv` 记录历史两频与四频的 ARI/NMI、列联表、对齐后的保留/流入/流出，以及在同一批核验训练日期上重算的规模和形状差异。
- `class_error_profiles.csv` 包含绝对误差贡献、分子/分母、偏差与低估/高估，网络误差使用 `class_error_network.csv` 的加总分母。 `class_error_pairs.csv` 对齐同频同 seed 验证窗口的真值。 `gpu_intervention_summary.csv` 仅在选择执行 GPU 阶段后写入。
- 每个 `candidates/{raw,row_l2}/k_<K>/manifest.json` 记录频率权重、来源及哈希、类尺度和稳定性分位。道路一致率的 <0.5、等于 0.5、不超过 0.5 和全部 draw 一致分别计数。所有标签保留固定的节点索引。

审阅后在命令中输入确定的预处理与 K。默认选择 ID 由预处理和 K 决定。可用 `--selection-id` 指定版本。

```bash
read -r -p '已确认的 preprocess K: ' chosen_preprocess chosen_k
python -m "$audit_module" --stage select --audit-id "$audit_id" \
  --preprocess "$chosen_preprocess" --k "$chosen_k"
```

选择包位于 `selected_classification/<selection_id>/`，scope 和 status 均为 `selected_for_stage2`。相同内容可重复交付，不同内容需要新 ID。包内 `manifest.json` 的 `paths` 都相对于包根，`selection_manifest.json` 记录来源和哈希。校验包内图和节点身份哈希与训练使用的数据一致，再用 `np.load(path, allow_pickle=False)` 加载 `road_class_ids.npy`，其形状为 (1406,)，类型为 int64。四频训练使用同一包、同一文件哈希及同一数组哈希。

每个 token `(b,t,n)` 使用固定的 `c[n]`，并按历史时间片自己的时段和官方日型计算 `time_id=24*day_type+hour`。`arranged_rest=0` 表示工作日，1 表示休息日，`hour=slot//12`。可用 `(c[n], time_id[b,t])` 或 `48*c[n]+time_id[b,t]`。第二阶段的结构为 Value32 + NID16 + TOD8 + JointHour8 + ST24 + 窗口位置8，交互表为 K×48×24，位置表为 12×8。未来四频从头训练这些嵌入，道路类固定，按各历史步查表即可。

## CPU2 归档

归档读取可访问的轻量报告，验证所有候选、选择包和文件 SHA256，在目标文件系统内暂存并发布。CPU2 卷在当前 GPU1 会话是只读的。请在 CPU2 上运行下列命令，或者在已确认可写的 CPU2 别名挂载上运行。CPU2 的 NFS 导出为 `/data`，命令先核对导出对应的实际本地路径。若 CPU2 上无法直接读取 GPU1 报告，使用已有的主机访问方式将该报告目录复制到 CPU2 的暂存目录，再传其实际路径。只需要轻量报告树。

```bash
# 在包含本审计代码的 CPU2 checkout 中执行
audit_module=analysis.mstt_temporal_mix_e_adaptive0_nid_audit.run
audit_id=gpu1-adaptive0-nid-four-frequency
cpu2_archive=/data/tzhang174/TrafficFlow
test -d "$cpu2_archive/xuancheng26/training_results_3s/datasets" || exit 1
read -r -p 'CPU2 可读的实际 audit report 目录: ' cpu2_source_report
python -m "$audit_module" --stage archive --audit-id "$audit_id" \
  --report-dir "$cpu2_source_report" --archive-root "$cpu2_archive" \
  --archive-status "/tmp/$audit_id-archive-status.json"
```

目标为 `<archive-root>/xuancheng26/training_results_3s/audits/mstt_temporal_mix_e_adaptive0_nid_audit/<audit_id>/`。原报告已归档后可用同一命令追加经明确选择的版本。若随后增加 GPU 证据或刷新验证表，给新报告快照指定新的 `--archive-id`。归档完成清单记录实际路径、文件数量和 SHA256，选定包可独立复制到第二阶段的输入根。
