# GPU1 四频流量与存量

[固定配置](../../../MSTT/configs/observation_correction/flow_stock.json) 基于 TimeE。
A 对应 matrix.json 的 controls。B 共享时空注意力，在同一空间残差后用两套带预归一化的 FFN。
C 从相同嵌入分别执行两个完整块。两者独立头按流入、流出、片初、片末拼接，流量末步作为投影特征。
D 保留单块和全网，仅两项物理 MAE 的监督选训练 20 日完整四态有活动的道路 S。
按 S 的五采样验证流入 MAE 选主轮，等价于用固定 A 接管 Z 后的全网最小值。副轮用 S 的验证目标。
原生预测和按角色拼接的 D* 分开存储。路表和排名在训练前冻结，排名仅使用每个训练日的 277 个目标片。
正式预检测得完整日四态和流入均为 254 条全零路，仅看目标窗则有 255 条。
索引 570 的道路 `34180201916` 在 4 月 5 日第 2 片的四态为 [1,1,0,0]，属于 S。

在 GPU1 已激活的 TrafficFlow 环境中核对 fstab、CPU2 导出和 UUID 锁目录。确认官方输出就在 CPU2，
再设置以下变量。从授权设备中非阻塞地逐卡尝试，首轮起无额外卡数限制。其他批次使用原有规则。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=mstt-obs-flow-stock-active-gpu1-v1
export TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$(findmnt -n -T "$TRAFFICFLOW_CPU2_OUTPUT_ROOT" -o SOURCE)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
OPS="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/operations/mstt_observation_correction/$TRAFFICFLOW_BATCH_ID"
python -B -u -m MSTT.run_flow_stock --stage all --detach
```

首启包含正式数据核对和 12 键清单。查看 controller.log、status.json、dispatch.jsonl 和 attempts。
已有 batch.json 的接管用原命令加 --resume。在途任务按 PID、启动令牌、锁和请求路径接管。
--stage stop 暂停派发。仅补发布用 --resume --stage archive，仅补审计用 --resume --stage audit。
--repair-uncommitted 只允许在尚未提交有效整轮且无在途任务时，配合 --resume 保全失败现场并切换修复签名。
训练按整轮恢复优化器、调度器、模型、采样器和随机状态。启动前同窗验证与初始 TimeE 参数对应关系，
不同分支的 dropout 调用次数不同。现有映射缓存只读，运行缓存、控制记录、临时训练目录按批次或 run 隔离。

梯度以固定采样 42 在每个训练和验证日的 36、96、144、216 片独立计算。原始项与投影项单列，
合计为投影项加 0.5 倍原始项，各任务按四通道总分母。两路私有参数只在各自内部比较。
同卡同批测推理时间。CPU 逐种子核对原件身份、时间、真值、原始投影和拼接，最后复算 D* 全网曲线。
审阅 summary 代次的四份分频表后将中文总报告写至仓外 review_body.md，列出批次、summary 代次、
四个相对链接。控制器已完整结束时执行

```bash
CUDA_VISIBLE_DEVICES="" python -B -u -m analysis.mstt_observation_correction.flow_stock.review < "$OPS/review_body.md"
```

逐项复验后报告交付到 report/gpu1 下的本批目录。入口不自动提交或推送。

本批首次 1h 探针在读取上游回执时因缺少 pathlib.Path 导入退出。用 --stage stop
暂停派发，已运行的训练正常结束后逐项调用同一个 publish 接口。修正导入并本地提交后，
在 --resume 之前仅执行一次
`CUDA_VISIBLE_DEVICES="" python -B -u -m analysis.mstt_observation_correction.flow_stock.reconcile`。
此操作要求旧控制器已完全停止，剔除这条导入后公共代码逐字节相同，训练源和既有审计源不变，
并核对退出记录、依赖、原件与发布回执。原始调度记录存入 operations 下的
`repairs/path_import`，在派发记录中分开保存实际执行版本和兼容版本。
不改训练、复用来源、CPU2 验收清单或任何原始结果。已获得下游回执后禁止再次执行。
