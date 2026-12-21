# 逐点明细和表

完整键为 dataset_id、physical_definition_version、split、sampling_seed、date、target_slot、edge_id。
各频 baseline/<频率>/source.json 中日期与道路顺序、日块回放误差、原始来源 SHA、锁定排名和常数均可核查。
同目录 points/<split>_<seed>_<date>.npz 的前两轴为 11…287 与 1406 条字符串道路。
其中 A/T/C 为投影后物理流入，X、q 六通道依次为进、出、起止积存、均速 km/h、快照数。空箱速度和计数为零。
Y 为全量流入。AFR_C、AFR_E 是独立分档，0 为零宽，正间距按固定切点分为 1–4，等于切点留在低档。
replay/<任务键>/points 同名日片只存 FP32 预测 P 和原始 action（λ、α 与 β 或 δ）。
H=T+(C−T)/3，nominal=T+((X0−0.1A)−(T−A))/3，expected 用 q0 代替 0.1A。
constant 使用同频验证常数，constant_Q4 用相应 Q4 的验证常数。only 与 mixed 在 Q4 采用 P，其余分别采用 T、H。
不截断或投影。由 d=P−T，r=Y−T，g=|r|−|r−d| 可无损重算动作与收益。

scores 按采样累计，summary 为等权均值与样本标准差。原始误差和 original，方法误差和 error。
net 为总改善，gain 为平均改善，relative 为相对降幅。good、harm 分别累计正改善和负改善的绝对值。
近零容差 1e-6 用于零动作、残差、平局。direction_hits 分母为 eligible（动作与残差均非零），
conditional_mae 以 moved 为分母。overshoot 表示同向越过目标，worse_overshoot 表示同向超过两倍残差。
negative 和 below_observed 为严格计数。q4 中 impact 为组内改善分摊至全网，original_share 是 T 误差份额。
days 与 daily_cells 为逐日采样与均值，daily_summary 的 difference 为 28–30 日减 26–27 日。
risk 中 bias 为预测减真值，residual 为真值减预测。训练口径只比较 seed 42。groups 合并该侧所有点，
T 与 X 按 1、2、3、5、10、20 左闭分档，gap 和 innovation 按 0.1、0.5、1、2、5 左闭分档。
hour 为日内小时，rest 为官方日型，post_Y_ge20 仅供事后分析。output0/1 与 action 同序。
训练记录按 1–100 轮编号，初始化另计。每任务 34700 次更新。run 路径相对 OUTPUT_ROOT。
artifact_manifest.json 按 parts 列表顺序拼接二进制，逐片检查 bytes 和 sha256 后核对整文件。

