# CPU2 信号周期与流入边界

批次 `timee_signal_bounds_cpu2_v1` 在 `exp/mstt-observation-correction` 上独立运行。
使用 CPU2 的 TrafficFlow 环境、系统 g++ 和 zlib。执行前进入该工作树根目录。
不要在 GPU4 启动。整个流程不使用 GPU、神经网络、SUMO 或其他批次的锁。

```bash
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
B=timee_signal_bounds_cpu2_v1
A="$TRAFFICFLOW_OUTPUT_ROOT/xuancheng26/training_results_3s/audits/mstt_observation_correction/$B"
OPS="$A/controller"
RUN=(python -B -u -m analysis.mstt_observation_correction.signal_bounds)
"${RUN[@]}" --detach
```

查看和控制同一批次时按需执行以下命令。

```bash
"${RUN[@]}" --status
tail -f "$OPS/controller.log"
tail -n 3 "$OPS"/attempts/extract/*/*/worker.log
"${RUN[@]}" --stop
# 等在途任务完成，状态为 stopped 或失败退出后再恢复
"${RUN[@]}" --resume --detach
cat "$OPS/commit.json"
git log -1 -- "analysis/mstt_observation_correction/report/cpu2/$B"
```

- 主进程新建会话，工作进程和流式扫描器继承独立文件锁。状态列出队列、资源、心跳、
  最近进度、读字节、等待点和 CPU 时钟。读取大文件时观察 rchar 和 ticks，不能只看物理磁盘字节。
  STOP 只停派发。资源不足自动等待，异常退出保留 attempts 中的日志和错误证据。
  已完成任务按阶段源码、依赖收据、输入版本和产物 SHA 校验，恢复时复用匹配项。
- 预检以正式清单枚举 29 天 260 块。训练统计 80 块，验证 80 块，测试 100 块。
  预检后按物理日一次读取原始压缩 FCD，单线程 C++ 同时更新全网四状态和每种采样，
  只保留当前驻留、稀疏队列证据、片段及日级统计。仅在暂存根保存扫描二进制中间量。
  原始 XML、ID、训练窗口和权重不交付。临时路网只调用三秒脚本的纯变换和校验函数。
- [SUMO 1.19 初始化](https://github.com/eclipse-sumo/sumo/blob/v1_19_0/src/netload/NLJunctionControlBuilder.cpp#L240-L253)
  使用全局秒减 offset 取模，本批 offset 全部为零。
  [静态程序计时](https://github.com/eclipse-sumo/sumo/blob/v1_19_0/src/microsim/traffic_lights/MSTrafficLightLogic.cpp#L66-L87)
  在非激活时照常推进，[默认 WAUT 切换](https://github.com/eclipse-sumo/sumo/blob/v1_19_0/src/microsim/traffic_lights/MSTLLogicControl.cpp#L758-L815)
  直接启用目标程序，[车辆移动前完成切换](https://github.com/eclipse-sumo/sumo/blob/v1_19_0/src/microsim/MSNet.cpp#L762-L780)。
  逐秒车道颜色和周期边界来自静态程序复原。所有路网程序、灯色、受控连接与正式 M 图信号清单核对。
  两源仅在 34180200000215 的右转连接 0 有已定位的 G/r 分歧，见 FIELDS.md。
  争议秒不作为该车道的红绿灯证据，其他分歧或任何时长错配仍阻断。
- 日块同时保存可见证据和隔离的事后核算。车距及条件表仅取训练日期。
  验证通过预登记的输入、MAE 和贡献恒等式后封存所有方法，测试不挑阈值。
  `act` 单独持久化动作，`validation/test` 才按同一键接入真值和 CPU2 冻结归档。
  见 [字段与复算](FIELDS.md)。测试曾用于其他科研探索。
- CPU2 原件位于 `$A/products/<阶段>/<任务>/<代次>`，最新有效代次以
  `$OPS/receipts/<阶段>/<任务>.json` 为准。清单与可恢复来源见 inventory 的 inputs.json。
  报告整代校验后交付 `analysis/mstt_observation_correction/report/cpu2/<批次>/<代次>`，
  本地仅提交本代报告正文与实验索引。生成版 QC 与清单保持原样。delivery.json 指向 CPU2，commit.json 须与本代提交和索引相符。禁止自动推送。
