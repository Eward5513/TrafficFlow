# Tartu 原件与静态核查

从 CPU2 指定工作树根目录执行，先检查数据盘挂载和四个环境根。原件位于
`data_root().parent / "Tartu"`，来源清单及各批次核查位于
`data_root() / "tartu"`。固定的[作者脚本](https://github.com/novinsh/traffic_forecasting/blob/19fd4ab5b12ddac348ebd1aee3eb687d47231d80/download_data.sh)
或任务原文只提供四个下载地址。不要执行该脚本。标定包取自 [Zenodo v1](https://zenodo.org/records/8125656)。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID="20261228T1600Z"
umask 027
python -B -m dataset.tartu.acquire --links "$LINKS" edgeinfo.csv tartu_edge.csv aggregated.zip data.zip
python -B -m dataset.tartu.acquire calibration_tartu_2023-06-01.zip
python -B -m dataset.tartu.scan
```

每次只指定待核验或缺失项。每文件加锁，完整核验后才发布。已有同名文件只读复核。
下载状态、失败隔离件、ZIP 全成员校验保存于 `audits/network_match/<批次>/acquisition/`。
若服务限流，先遵循其等待提示。不要更换网络绕过限制或用替代路网。

`scan` 仅依赖前四个文件。结果按生成时间写入本批的 `trajectory/`。
`daily.csv`、`summary.json` 给逐日及总量，合计按全集去重。每个日期的
`*_trips.csv.gz` 用去表头后的起始行和长度定位原记录。相同日期和车辆标识须为
一个连续块，跨缓冲区不换趟，发现回跳到之前的标识会停止验收。
`*_edges.csv`、`*_pairs.csv` 保留出现次数、涉及趟数和问题标记。
此阶段只判断表内连通，`sumo_unchecked` 的分子和比例留空，所有分母均为未判定。
