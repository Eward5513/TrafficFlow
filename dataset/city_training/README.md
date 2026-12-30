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

## 全批、恢复及核验

在上述环境下，以下第一条按两城全量执行，第二条接续已完成生成的批次。
控制器由锁保护，每阶段只在齐备后进入下一阶段。第三条只从官方路径核验两类原件。
工作进程退出后按日志和失败原因接续。不得改写已封存的日矩阵或从异源批次跳过步骤。
输出有冲突时隔离并查清原因，科学输入或算法变更应另取批次，保留原件。
```bash
python -B -m dataset.city_training.run run
python -B -m dataset.city_training.run run --stages audit publish readback archive
python -B -m dataset.city_training.run verify
```

只有归档控制记录误用训练回执摘要时，重新执行
`python -B -m dataset.city_training.run run --stages archive` 会先把有误的封存记录原样
保存到本批控制目录的 `<city>/superseded/<旧检查记录摘要>/`，再核对两份正式清单和
各自的回执。归档文件保持原位。其他校验不符需定位原因。

完成后执行 `python -B -m dataset.city_training.delivery`。该入口核对所有任务和进程退出、
正式目录文件集与两类回执，禁止读取器打开暂存区及本城包外的数据文件，再次解析全部日单元，
按三个划分抽取固定和波动设置实读两种任务。两城均通过后生成本批两篇报告并更新其索引行。
与既有报告冲突时停止写入。重入不更改已交付的相同报告。

两种任务均使用 `$TRAFFICFLOW_DATA_ROOT/<city>/training_data`。以 `shared/units.csv`
查到种子、设置、日期与窗口相对位置，任务清单为 `shared/AllSpC2All.json` 和
`shared/I2I.json`。变量区间为 p5_p15、p5_p35、p10_p30，各 30min、1h、2h、day。
固定档用 `fixed_uniform` 和 p10 或 p20。全部都有五个采样种子和三个 split。
读取单个正式日期不需设置批次号。以下入口仅读取一个真实日期，不构造模型。
```bash
python -B -m dataset.city_training.reader dongguan fixed_uniform p20 46 validation 2023_03_18 I2I
python -B -m dataset.city_training.reader tartu variable_30min_p10_p30 p10_p30 42 train 2023_06_01 AllSpC2All
```
```python
from dataset.city_training.reader import read_day

day = read_day("tartu", "fixed_uniform", "p10", 43, "test", "2023_06_11", "AllSpC2All")
x, y = day["x"], day["y"]
print(x.shape, y.shape, day["target_slot"][[0, 138, 276]], day["calendar"])
```

`x_raw` 和 `y_raw` 保留原值，`input_scaler` 与 `target_scaler` 各为均值及标准差向量。
六通道的标签从 `all.npz` 加载。I2I 只需 `inflow.npz`。采用按日 CPU 适配器，
无需其他三种单通道任务。训练程序以后应显式传入城市、N、图、清单、日期类型及
本城先验，避免宣城的硬编码参数与日期。五种子是车辆抽样版本。

审计路径为 `<city>/audits/training_data/<batch>/g01/`。
`sources/` 存逐日输入、逐秒车数和偏移、跨边差异，`network/` 是全网原序和连接，
`physical/` 每日全网四态、车秒、速度和与残差，`sampling/` 含分段人数和名单摘要。
`days/` 从 tripinfo 和原始 FCD 复查，`summary/` 含分布、冻结参数和覆盖率，
`execution/` 存各阶段证据和读回明细。空分母在 JSON 为 null，在 CSV 留空。
两类根目录各有 manifest.json 和 receipt.json。清单不包含自身及回执，
相对链接按链接字符串校验并核实指向本城数据包内。发布只对本批封存物建立同盘硬链接，
正式文件独立存续。成品、审计和中间缓存均按只读处理。
