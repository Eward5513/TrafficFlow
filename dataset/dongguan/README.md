# 东莞 UrbanLPR 原始资料

仅在 CPU2 的观测建模分支进行静态整理。原件目录为 `data_root().parent / "Dongguan"`，
旧 `data_root()/dongguan/source.json` 保持原状。批次目录为
`dongguan/audits/source_preparation/$TRAFFICFLOW_BATCH_ID`，整理目录为
`dongguan/prepared/cef5cd428eaf_$TRAFFICFLOW_BATCH_ID`。不提供仿真、路由或训练入口。

在工作树根加载本机交互环境后设置代码根。需要 Python 3.12、Pillow、NumPy、SciPy、
PyArrow 和 Osmium CLI。本批在数据盘临时目录单独解包 Ubuntu osmium-tool 1.11.1-1build2
和 PyPI pyarrow 20.0.0 CPython 3.12 manylinux_2_28 x86_64，使用发行方 SHA-256 核验。
将 `$TMPDIR/osm/usr/bin` 加到 PATH，`$TMPDIR/arrow` 加到 PYTHONPATH。
新批次更换批次号，恢复保持原值。

```bash
umask 027
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
export TRAFFICFLOW_BATCH_ID=20261229T1122Z
export TMPDIR="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/dongguan-$TRAFFICFLOW_BATCH_ID"
export PATH="$TMPDIR/osm/usr/bin:$PATH" PYTHONPATH="$TMPDIR/arrow"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OSMIUM_POOL_THREADS=4
python -B -m dataset.dongguan.acquire references
python -B -m dataset.dongguan.acquire geofabrik
```

先查批次事件日志、进程启动时钟、锁和已发布清单。相同阶段互斥。重入只接受同内容文件，
保留失败记录。参考页按批次留存，逐项查看 `references.jsonl`，网络不可达时仍可核验本地包。
全国图按 HTTPS 目录、固定 ETag、长度和可用的源站摘要核查，同一批次的隐藏分片
支持断点续传。完整解析后原子发布并回读。若版本变化或分片损坏，保留原件和旧批次，
查明原因后在独立批次重新获取。底图由 [Geofabrik](https://download.geofabrik.de/asia/china/index.html)
提供，© OpenStreetMap contributors，[ODbL 1.0](https://www.openstreetmap.org/copyright)。
