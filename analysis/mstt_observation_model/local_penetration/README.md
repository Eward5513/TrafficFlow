# CPU2 四频局部渗透率审计

估计固定全量与发车日程后，局部比例相对同次全城比例的均方偏离中，重复抽车可保留的部分和剩余抽样噪声。只读宣城 R 级 3 秒相位 `independent_fcd_v1` 的全量与 `variable_{30min,1h,2h,day}_p5_p15` 五种子原始计数和发布元数据。无需模型、GPU、FCD、车辆 ID 名单、标准化值或滑窗张量。公式、键和复算步骤见 [FIELDS.md](FIELDS.md)。

## 授权执行后在 CPU2 启动

从此工作树根目录打开交互式 Bash。每个新终端都先执行这一段。CPU2 的 bashrc 激活 trafficflow 环境，默认代码根指向另一个工作树，因此最后按当前目录重设。下面的 ID 用作本轮唯一名称，恢复时沿用同一值。若已有同名正式报告，另一次独立审计须换新 ID。

```bash
source ~/.bashrc
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
cd "$TRAFFICFLOW_CODE_ROOT"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
module=analysis.mstt_observation_model.local_penetration
audit_id=local_p5_p15_cpu2_20261220_01
work="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/local_penetration_$audit_id"
git branch --show-current
git status --short --branch
```

确认分支为 `exp/mstt-observation-model` 且实现已独立提交。正式全流程在前台执行，可在第二个终端查询。

```bash
git branch --show-current
python -B -m "$module" --stage all --audit-id "$audit_id" --workers 116
```

只读状态和日志。时间戳为 Unix 秒，吞吐和 ETA 按当前阶段计，暂无速度时 ETA 为 null。进程消失或心跳停止不能证明通过。

```bash
python -B -m "$module" --stage status --audit-id "$audit_id"
tail -n 5 "$work/progress.jsonl"
```

失败时先查看 `$work/failure_*.log` 和按阶段、任务命名的堆栈。身份冲突、缺种子或非法数据须保留并报告。修复实现须另做本地代码提交。确认无同 ID 进程运行后续跑。

```bash
git branch --show-current
python -B -m "$module" --stage all --audit-id "$audit_id" --workers 116 --resume
```

- `preflight` 核对身份、日程、源文件、全量、部分计数、抽车证据和可选标签，原子写入部分计数缓存。任何非 status 阶段都重新清点来源和读取 29 份共享真值。
- `compute` 含预检，产出 116 个频率×日期统计分片和收据。`report --resume` 只接受完整匹配的统计分片，执行确定性归并、日期重抽样、制表、制图和发布。`all` 连续执行上述阶段。
- 同一临时目录首次创建后，再用该 ID 进入下一阶段必须加 `--resume`。进程持有独立 flock。分片签名绑定全批输入内容、计算源码、NumPy 版本、配置、schema、频率、日期和种子。载荷与收据均校验 SHA-256。单改制表或报告可复用计算分片。全批任一输入改变令原计算指纹失效。缺任务时拒绝发布，已有正式目录永不覆盖。
- 申请 116 个单线程进程。按 CPU affinity、cgroup v2 各层配额、预留 4 核、1 分钟负载、I/O 压力和内存压低并发。内存按每进程 1 GiB 加 4 GiB 余量规划。全量在父进程按日只读共享，部分缓存约 3.8 GB，按任务只读映射。进度文件由父进程写入。汇总单进程执行，按频率加载，跨日均值按 128 次重抽样一批计算。
- 发布路径为 `analysis/mstt_observation_model/report/cpu2/<audit_id>/`。原件保留在 `$work/package_*`。只有全流程或报告阶段成功、`published=true`、目标目录的 `QC.json` 技术通过并核实清单才算完成。提交前单独复核文件、分片及新提交 blob 的大小，只暂存该 ID 的正式交付目录。程序不执行 Git 写入。

## 身份依据

根 README 中旧的顶层 sampling_seeds 与非 3 秒目录不适用。取 `data_root.xuancheng26_training_3s_root()` 下的 shared、graph、full_flow 和 datasets。四份 manifest 通过 schedule_sha256 关联日期，日期取 shared/split_manifest.json，按日程的实际日期集合与分段复核。各频依据生成器的规范哈希、确定性 u 和映射公式校验，抽样组按实际发车时刻左闭右开，整车轨迹保留。

`audit/stage_vehicles.json` 可能同时包含多个 dataset，按对应 ID 过滤后逐日逐种子核对。若有 day_identity.json，核对日程、物理定义、节点、抽样名单哈希及可用的 CSV 哈希。旧身份可能没有 partial_csv_sha256，清单单列 csv_link，独立计算现有 CSV 哈希。缺历史哈希时只能验证现有计数和可用证据，不能从计数证明逐车选择。可选证据缺失与存在但冲突分开处理。
