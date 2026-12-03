# Adaptive32 道路类别硬路由专家

四组实验都从 `state_aux_gate_adaptive32_projected_all_monitor` 的配置出发，不加载 D 组 checkpoint。道路类别由训练集平均 inflow 的十分位合并而来：D1–D3、D4–D5、D6–D7、D8–D10。四个频率和所有采样种子使用同一份分类。没有可学习 router，也没有负载均衡损失。

| 组 | 实验号 | 专家模块 |
| --- | --- | --- |
| E1 | `ad32_roadclass4_expert_ffn` | SwiGLU |
| E2 | `ad32_roadclass4_expert_head` | flatten head |
| E3 | `ad32_roadclass4_expert_ffn_head` | SwiGLU 和 head |
| E4 | `ad32_roadclass4_expert_value_ffn_head` | 四状态 Value MLP、SwiGLU 和 head |

速度/计数门控、时间注意力、空间注意力和守恒投影保持共享。专家在共享模块初始化之后复制，并恢复随机数状态，使同名共享参数与同一种子的 D 组初始化一致。

调度器是 `MSTT/run_ad32_road_class_experts.py`。它不结束其他队列的进程；其他仍在运行的调度器还有待启动任务时，本队列继续等待。每张物理 GPU 同时只跑一个任务。

审计脚本是 `audit_queue.py`。已保存的测试预测用于全量误差。专家交换使用一个验证窗口，并在结果里标明抽样范围。精度变差不会跳过机制审计。
