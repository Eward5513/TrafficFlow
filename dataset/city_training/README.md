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
