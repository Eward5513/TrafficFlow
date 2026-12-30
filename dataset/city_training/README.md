# CPU2 双城道路重建数据

在 CPU2 的 `exp/mstt-observation-model` 工作树根使用本机 trafficflow 环境。
本批固定为东莞 R9 与 Tartu R8，复用其逐秒观测。无模拟和模型入口。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261230T1414Z
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
umask 027
python -B -m dataset.city_training.run run --stages network scan
python -B -m dataset.city_training.run status
```

`$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/city-training-$TRAFFICFLOW_BATCH_ID/` 保存批计划、
阶段清单、尝试和事件，独占控制锁随进程继承。先查 events.jsonl 的进程启动时刻、
各日期 .log 中的秒数和对应 seal.json。相同命令重入会核对合同、完整文件集、长度和摘要。
例如仅接续东莞一天可用 `run --stages scan --city dongguan --day 2023_03_06`，
之后再用完整范围复核。未封存尝试留在 attempts，异源冲突禁止覆盖。
`CITY_WORKERS` 可对资源调度施加更低上限。

每城仅消费锁定清单内的原生 XML。流式读取按行排版的 SUMO 1.4 版本，
内置 zlib 解码支持串联成员。完整 ID 按字典序建立可逆编号并逐日重建名单。
70 列成员各自独立，末列之外另计全量。扫描过程中只在完整网络计量，
按指纹核对路线、分钟边界和逐秒在网人口。exitTimes 用于诊断，不能补入标签。
内部车道归属来自 XML 的实际 lane 和 connection 链。日级缓存存储顺序为
`[288, 外部道路, 71]`，每格存 float64 速度和、int32 计数、流入、流出、片尾快照。
外部驻留段按行程序号、路段列、车秒数保留，另存逐趟外部车秒，供独立对账。

生成日矩阵与窗口使用同一批环境。控制器会先重验已完成的网和日期。
```bash
python -B -m dataset.city_training.run run --stages shared observations fit windows
```

两城以各自训练日 288 格总流入严格为正的 XML 外边成图。共享目标只取
第 11–287 格，四态输入保留历史重叠，速度与计数在每日 288 格上拟合。
所有输入只使用本设置 seed 42 的训练日期。两固定键的额外参数按
`all_sp_c_normalization.json` 的 `by_key` 索引。单键波动保留宣城格式。
四态底稿及独立流入和六通道文件每日各 277 个窗口。
用 `--stages windows --city tartu --day 2023_06_10 --group 69` 可只接续
对应缺失单元。组号为 contract.SETTINGS 的零基序号乘 5 再加采样种子减 42。
