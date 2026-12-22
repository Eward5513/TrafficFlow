# E 组共享空间 Q/K 的早晚高峰分化

问题：E 用同一套空间投影产生随早晚高峰变化的注意力时，Q、K 和输入表征各起什么作用，Q/K 参数本身还有没有稳定的分时学习冲突。

同峰/跨峰差距：30min validation：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 30min test：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 1h validation：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 1h test：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 2h validation：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 2h test：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 day validation：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。 day test：差距主要落在 k_only。 Q 的范数份额没有集中到单个 head。

Time16 与 Adaptive32：没有频率同时在验证和测试上显示 Time16 通过空间 Q/K 解释了一半以上的 inflow 变化。 30min 的空间 Q/K 注入没有解释 Time16 跨峰差的一半以上。 1h 的空间 Q/K 注入没有解释 Time16 跨峰差的一半以上。 2h 的空间 Q/K 注入没有解释 Time16 跨峰差的一半以上。 day 的空间 Q/K 注入没有解释 Time16 跨峰差的一半以上。 30min 的 Adaptive32 影响以 adaptive_road 最大，且验证和测试同号。 1h 的 Adaptive32 影响以 adaptive_road 最大，且验证和测试同号。 2h 的 Adaptive32 影响以 adaptive_road 最大，且验证和测试同号。 day 的 Adaptive32 影响以 adaptive_road 最大，且验证和测试同号。

共享 Q/K 梯度：可比较频率上，Q 和 K 没有比 V、O、FFN 更稳定地冲突，验证和测试同向。当前更支持维持共享投影。冻结干预不能代替独立训练。

冻结干预只描述当前 E。专家是否提升要由独立训练验证。抽样按日期对齐，五个采样 seed 不另算成独立日期。阈值在跑正式审计之前写死。

## 样本

共同槽位在分散取样前有 12465 个。分散规则：floor((i+0.5)*count/cap) within each split, seed, date and period, cap 2。
上限：{'forward_window_cap': None, 'gradient_pair_cap': None, 'forward_windows': 270, 'gradient_pairs': 45}。
历史完全落在目标时段内的窗口：{'30min': 135, '1h': 135, '2h': 135, 'day': 135}。靠近边界、至少一步落在时段外：{'30min': 135, '1h': 135, '2h': 135, 'day': 135}。

## 逐频交换

### 30min
窗口 270，纳入交换 180，未纳入 90。回放最大差 0.000000。
- validation AM donor → PM target：q_only 日期均值 0.164562，配对 40，逐日剔除最大变化 0.025009；k_only 日期均值 1.431618，配对 40，逐日剔除最大变化 0.200584；qk 日期均值 1.608476，配对 40，逐日剔除最大变化 0.177398；interaction 日期均值 0.012296，配对 40，逐日剔除最大变化 0.026006。
  Time16 全路径 time_full 日期均值 2.327274，配对 40，逐日剔除最大变化 0.644248；Q/K 注入 time_isolated 日期均值 0.513398，配对 40，逐日剔除最大变化 0.090516。
  Adaptive32 adaptive_road 日期均值 5.595258，配对 40，逐日剔除最大变化 0.059396；adaptive_position 日期均值 0.031225，配对 40，逐日剔除最大变化 0.010764；adaptive_interaction 日期均值 1.317395，配对 40，逐日剔除最大变化 0.175375。
- validation PM donor → AM target：q_only 日期均值 0.211791，配对 40，逐日剔除最大变化 0.089116；k_only 日期均值 1.054547，配对 40，逐日剔除最大变化 0.271223；qk 日期均值 1.111683，配对 40，逐日剔除最大变化 0.263091；interaction 日期均值 -0.154654，配对 40，逐日剔除最大变化 0.110429。
  Time16 全路径 time_full 日期均值 2.580110，配对 40，逐日剔除最大变化 0.254861；Q/K 注入 time_isolated 日期均值 0.232117，配对 40，逐日剔除最大变化 0.060352。
  Adaptive32 adaptive_road 日期均值 6.341965，配对 40，逐日剔除最大变化 0.189281；adaptive_position 日期均值 0.073527，配对 40，逐日剔除最大变化 0.010376；adaptive_interaction 日期均值 1.713760，配对 40，逐日剔除最大变化 0.239799。
- test AM donor → PM target：q_only 日期均值 0.175038，配对 50，逐日剔除最大变化 0.024541；k_only 日期均值 2.053752，配对 50，逐日剔除最大变化 0.180937；qk 日期均值 2.175822，配对 50，逐日剔除最大变化 0.150417；interaction 日期均值 -0.052968，配对 50，逐日剔除最大变化 0.023585。
  Time16 全路径 time_full 日期均值 2.522282，配对 50，逐日剔除最大变化 0.447183；Q/K 注入 time_isolated 日期均值 0.880732，配对 50，逐日剔除最大变化 0.055825。
  Adaptive32 adaptive_road 日期均值 5.748542，配对 50，逐日剔除最大变化 0.214939；adaptive_position 日期均值 0.019251，配对 50，逐日剔除最大变化 0.004803；adaptive_interaction 日期均值 1.016688，配对 50，逐日剔除最大变化 0.071167。
- test PM donor → AM target：q_only 日期均值 0.286315，配对 50，逐日剔除最大变化 0.104644；k_only 日期均值 1.222648，配对 50，逐日剔除最大变化 0.035093；qk 日期均值 1.385633，配对 50，逐日剔除最大变化 0.059650；interaction 日期均值 -0.123330，配对 50，逐日剔除最大变化 0.080607。
  Time16 全路径 time_full 日期均值 1.870812，配对 50，逐日剔除最大变化 0.244226；Q/K 注入 time_isolated 日期均值 0.162834，配对 50，逐日剔除最大变化 0.068334。
  Adaptive32 adaptive_road 日期均值 6.109453，配对 50，逐日剔除最大变化 0.461990；adaptive_position 日期均值 0.041519，配对 50，逐日剔除最大变化 0.013353；adaptive_interaction 日期均值 1.386209，配对 50，逐日剔除最大变化 0.275123。
表征对数 45，logits 重构最大差 0.000003，反向走廊 top-k 命中 0 / 900。
A reverse corridor is the unique road whose from_junction/to_junction swap. A[query, key] means the query update takes information from the key road. Traffic on a road runs from_junction to to_junction. Graph neighbors are not reverse corridors.

### 1h
窗口 270，纳入交换 180，未纳入 90。回放最大差 0.000000。
- validation AM donor → PM target：q_only 日期均值 0.098171，配对 40，逐日剔除最大变化 0.027301；k_only 日期均值 2.530207，配对 40，逐日剔除最大变化 0.228890；qk 日期均值 2.700165，配对 40，逐日剔除最大变化 0.181332；interaction 日期均值 0.071787，配对 40，逐日剔除最大变化 0.034447。
  Time16 全路径 time_full 日期均值 1.061828，配对 40，逐日剔除最大变化 0.292097；Q/K 注入 time_isolated 日期均值 0.705869，配对 40，逐日剔除最大变化 0.264932。
  Adaptive32 adaptive_road 日期均值 5.429015，配对 40，逐日剔除最大变化 0.228110；adaptive_position 日期均值 0.122317，配对 40，逐日剔除最大变化 0.008564；adaptive_interaction 日期均值 1.311529，配对 40，逐日剔除最大变化 0.128398。
- validation PM donor → AM target：q_only 日期均值 0.122069，配对 40，逐日剔除最大变化 0.094019；k_only 日期均值 1.413613，配对 40，逐日剔除最大变化 0.521590；qk 日期均值 1.296290，配对 40，逐日剔除最大变化 0.493969；interaction 日期均值 -0.239392，配对 40，逐日剔除最大变化 0.095978。
  Time16 全路径 time_full 日期均值 2.480585，配对 40，逐日剔除最大变化 1.037869；Q/K 注入 time_isolated 日期均值 -0.095853，配对 40，逐日剔除最大变化 0.080790。
  Adaptive32 adaptive_road 日期均值 7.489085，配对 40，逐日剔除最大变化 0.185241；adaptive_position 日期均值 0.075052，配对 40，逐日剔除最大变化 0.011164；adaptive_interaction 日期均值 1.853152，配对 40，逐日剔除最大变化 0.209121。
- test AM donor → PM target：q_only 日期均值 0.070992，配对 50，逐日剔除最大变化 0.023790；k_only 日期均值 2.926313，配对 50，逐日剔除最大变化 0.219535；qk 日期均值 3.006223，配对 50，逐日剔除最大变化 0.184741；interaction 日期均值 0.008918，配对 50，逐日剔除最大变化 0.045966。
  Time16 全路径 time_full 日期均值 1.113521，配对 50，逐日剔除最大变化 0.280304；Q/K 注入 time_isolated 日期均值 0.872164，配对 50，逐日剔除最大变化 0.113173。
  Adaptive32 adaptive_road 日期均值 5.805739，配对 50，逐日剔除最大变化 0.171427；adaptive_position 日期均值 0.082358，配对 50，逐日剔除最大变化 0.017888；adaptive_interaction 日期均值 1.229439，配对 50，逐日剔除最大变化 0.069348。
- test PM donor → AM target：q_only 日期均值 0.133871，配对 50，逐日剔除最大变化 0.086598；k_only 日期均值 1.228311，配对 50，逐日剔除最大变化 0.166034；qk 日期均值 1.176450，配对 50，逐日剔除最大变化 0.171090；interaction 日期均值 -0.185732，配对 50，逐日剔除最大变化 0.097349。
  Time16 全路径 time_full 日期均值 1.760685，配对 50，逐日剔除最大变化 0.204349；Q/K 注入 time_isolated 日期均值 -0.214103，配对 50，逐日剔除最大变化 0.091675。
  Adaptive32 adaptive_road 日期均值 7.231707，配对 50，逐日剔除最大变化 0.425054；adaptive_position 日期均值 0.021345，配对 50，逐日剔除最大变化 0.024958；adaptive_interaction 日期均值 1.442825，配对 50，逐日剔除最大变化 0.286175。
表征对数 45，logits 重构最大差 0.000003，反向走廊 top-k 命中 0 / 900。
A reverse corridor is the unique road whose from_junction/to_junction swap. A[query, key] means the query update takes information from the key road. Traffic on a road runs from_junction to to_junction. Graph neighbors are not reverse corridors.

### 2h
窗口 270，纳入交换 180，未纳入 90。回放最大差 0.000000。
- validation AM donor → PM target：q_only 日期均值 0.096417，配对 40，逐日剔除最大变化 0.014221；k_only 日期均值 2.988496，配对 40，逐日剔除最大变化 0.345562；qk 日期均值 3.156489，配对 40，逐日剔除最大变化 0.302075；interaction 日期均值 0.071576，配对 40，逐日剔除最大变化 0.029266。
  Time16 全路径 time_full 日期均值 2.823496，配对 40，逐日剔除最大变化 0.809356；Q/K 注入 time_isolated 日期均值 0.913392，配对 40，逐日剔除最大变化 0.249065。
  Adaptive32 adaptive_road 日期均值 5.864492，配对 40，逐日剔除最大变化 0.157095；adaptive_position 日期均值 0.143188，配对 40，逐日剔除最大变化 0.003593；adaptive_interaction 日期均值 1.536280，配对 40，逐日剔除最大变化 0.091558。
- validation PM donor → AM target：q_only 日期均值 0.172330，配对 40，逐日剔除最大变化 0.093937；k_only 日期均值 1.585741，配对 40，逐日剔除最大变化 0.524427；qk 日期均值 1.620880，配对 40，逐日剔除最大变化 0.588104；interaction 日期均值 -0.137191，配对 40，逐日剔除最大变化 0.063364。
  Time16 全路径 time_full 日期均值 1.635533，配对 40，逐日剔除最大变化 0.337030；Q/K 注入 time_isolated 日期均值 -0.137471，配对 40，逐日剔除最大变化 0.113577。
  Adaptive32 adaptive_road 日期均值 7.991451，配对 40，逐日剔除最大变化 0.219855；adaptive_position 日期均值 0.165780，配对 40，逐日剔除最大变化 0.012668；adaptive_interaction 日期均值 1.479385，配对 40，逐日剔除最大变化 0.174760。
- test AM donor → PM target：q_only 日期均值 0.052279，配对 50，逐日剔除最大变化 0.014360；k_only 日期均值 2.658581，配对 50，逐日剔除最大变化 0.178147；qk 日期均值 2.809367，配对 50，逐日剔除最大变化 0.168440；interaction 日期均值 0.098507，配对 50，逐日剔除最大变化 0.026259。
  Time16 全路径 time_full 日期均值 1.844129，配对 50，逐日剔除最大变化 0.196597；Q/K 注入 time_isolated 日期均值 0.428649，配对 50，逐日剔除最大变化 0.189880。
  Adaptive32 adaptive_road 日期均值 5.118111，配对 50，逐日剔除最大变化 0.293388；adaptive_position 日期均值 0.101227，配对 50，逐日剔除最大变化 0.036094；adaptive_interaction 日期均值 1.121245，配对 50，逐日剔除最大变化 0.056421。
- test PM donor → AM target：q_only 日期均值 0.235105，配对 50，逐日剔除最大变化 0.061060；k_only 日期均值 1.279270，配对 50，逐日剔除最大变化 0.368627；qk 日期均值 1.373359，配对 50，逐日剔除最大变化 0.423518；interaction 日期均值 -0.141017，配对 50，逐日剔除最大变化 0.115951。
  Time16 全路径 time_full 日期均值 1.802129，配对 50，逐日剔除最大变化 0.105981；Q/K 注入 time_isolated 日期均值 -0.195185，配对 50，逐日剔除最大变化 0.206127。
  Adaptive32 adaptive_road 日期均值 6.968185，配对 50，逐日剔除最大变化 0.396625；adaptive_position 日期均值 0.080803，配对 50，逐日剔除最大变化 0.053729；adaptive_interaction 日期均值 1.191521，配对 50，逐日剔除最大变化 0.160418。
表征对数 45，logits 重构最大差 0.000003，反向走廊 top-k 命中 7 / 900。
A reverse corridor is the unique road whose from_junction/to_junction swap. A[query, key] means the query update takes information from the key road. Traffic on a road runs from_junction to to_junction. Graph neighbors are not reverse corridors.

### day
窗口 270，纳入交换 180，未纳入 90。回放最大差 0.000000。
- validation AM donor → PM target：q_only 日期均值 0.083697，配对 40，逐日剔除最大变化 0.032673；k_only 日期均值 2.462706，配对 40，逐日剔除最大变化 0.400789；qk 日期均值 2.607282，配对 40，逐日剔除最大变化 0.373324；interaction 日期均值 0.060879，配对 40，逐日剔除最大变化 0.042647。
  Time16 全路径 time_full 日期均值 2.108103，配对 40，逐日剔除最大变化 0.472209；Q/K 注入 time_isolated 日期均值 0.730529，配对 40，逐日剔除最大变化 0.369718。
  Adaptive32 adaptive_road 日期均值 5.726341，配对 40，逐日剔除最大变化 0.140349；adaptive_position 日期均值 0.097893，配对 40，逐日剔除最大变化 0.004906；adaptive_interaction 日期均值 1.697393，配对 40，逐日剔除最大变化 0.215844。
- validation PM donor → AM target：q_only 日期均值 0.243682，配对 40，逐日剔除最大变化 0.083979；k_only 日期均值 2.000286，配对 40，逐日剔除最大变化 0.266472；qk 日期均值 2.050900，配对 40，逐日剔除最大变化 0.231527；interaction 日期均值 -0.193068，配对 40，逐日剔除最大变化 0.085664。
  Time16 全路径 time_full 日期均值 2.829786，配对 40，逐日剔除最大变化 0.340654；Q/K 注入 time_isolated 日期均值 0.102209，配对 40，逐日剔除最大变化 0.109269。
  Adaptive32 adaptive_road 日期均值 7.023135，配对 40，逐日剔除最大变化 0.300331；adaptive_position 日期均值 0.090269，配对 40，逐日剔除最大变化 0.013672；adaptive_interaction 日期均值 1.763545，配对 40，逐日剔除最大变化 0.223624。
- test AM donor → PM target：q_only 日期均值 0.014110，配对 50，逐日剔除最大变化 0.014363；k_only 日期均值 2.647725，配对 50，逐日剔除最大变化 0.334540；qk 日期均值 2.759859，配对 50，逐日剔除最大变化 0.322148；interaction 日期均值 0.098023，配对 50，逐日剔除最大变化 0.034079。
  Time16 全路径 time_full 日期均值 1.433835，配对 50，逐日剔除最大变化 0.264979；Q/K 注入 time_isolated 日期均值 0.692017，配对 50，逐日剔除最大变化 0.295274。
  Adaptive32 adaptive_road 日期均值 5.154534，配对 50，逐日剔除最大变化 0.261963；adaptive_position 日期均值 0.115953，配对 50，逐日剔除最大变化 0.037734；adaptive_interaction 日期均值 1.377325，配对 50，逐日剔除最大变化 0.083110。
- test PM donor → AM target：q_only 日期均值 0.309967，配对 50，逐日剔除最大变化 0.091346；k_only 日期均值 1.600566，配对 50，逐日剔除最大变化 0.176451；qk 日期均值 1.646826，配对 50，逐日剔除最大变化 0.157182；interaction 日期均值 -0.263706，配对 50，逐日剔除最大变化 0.125897。
  Time16 全路径 time_full 日期均值 1.995804，配对 50，逐日剔除最大变化 0.252293；Q/K 注入 time_isolated 日期均值 0.198271，配对 50，逐日剔除最大变化 0.031435。
  Adaptive32 adaptive_road 日期均值 6.505610，配对 50，逐日剔除最大变化 0.275232；adaptive_position 日期均值 0.020030，配对 50，逐日剔除最大变化 0.008037；adaptive_interaction 日期均值 1.401626，配对 50，逐日剔除最大变化 0.176832。
表征对数 45，logits 重构最大差 0.000004，反向走廊 top-k 命中 4 / 900。
A reverse corridor is the unique road whose from_junction/to_junction swap. A[query, key] means the query update takes information from the key road. Traffic on a road runs from_junction to to_junction. Graph neighbors are not reverse corridors.

## 梯度

### 30min
- test ffn 早晚 cosine 日期均值 0.847037，负余弦比例 0.000000，配对 25，逐日剔除最大变化 0.025872。
- validation ffn 早晚 cosine 日期均值 0.860318，负余弦比例 0.000000，配对 20，逐日剔除最大变化 0.047822。
- test k_norm 早晚 cosine 日期均值 0.245240，负余弦比例 0.360000，配对 25，逐日剔除最大变化 0.128583。
- validation k_norm 早晚 cosine 日期均值 -0.272770，负余弦比例 0.650000，配对 20，逐日剔除最大变化 0.175785。
- test q_norm 早晚 cosine 日期均值 0.245240，负余弦比例 0.360000，配对 25，逐日剔除最大变化 0.128583。
- validation q_norm 早晚 cosine 日期均值 -0.272770，负余弦比例 0.650000，配对 20，逐日剔除最大变化 0.175785。
- test spatial_k 早晚 cosine 日期均值 0.273473，负余弦比例 0.400000，配对 25，逐日剔除最大变化 0.169860。
- validation spatial_k 早晚 cosine 日期均值 -0.113359，负余弦比例 0.550000，配对 20，逐日剔除最大变化 0.227152。
- test spatial_o 早晚 cosine 日期均值 0.286097，负余弦比例 0.360000，配对 25，逐日剔除最大变化 0.215038。
- validation spatial_o 早晚 cosine 日期均值 0.059434，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.143799。
- test spatial_q 早晚 cosine 日期均值 0.341401，负余弦比例 0.240000，配对 25，逐日剔除最大变化 0.125024。
- validation spatial_q 早晚 cosine 日期均值 0.028046，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.131514。
- test spatial_v 早晚 cosine 日期均值 0.295259，负余弦比例 0.400000，配对 25，逐日剔除最大变化 0.170200。
- validation spatial_v 早晚 cosine 日期均值 -0.042032，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.166944。

### 1h
- test ffn 早晚 cosine 日期均值 0.814868，负余弦比例 0.000000，配对 25，逐日剔除最大变化 0.042226。
- validation ffn 早晚 cosine 日期均值 0.890721，负余弦比例 0.000000，配对 20，逐日剔除最大变化 0.017287。
- test k_norm 早晚 cosine 日期均值 0.404616，负余弦比例 0.280000，配对 25，逐日剔除最大变化 0.167799。
- validation k_norm 早晚 cosine 日期均值 -0.087278，负余弦比例 0.550000，配对 20，逐日剔除最大变化 0.155215。
- test q_norm 早晚 cosine 日期均值 0.404616，负余弦比例 0.280000，配对 25，逐日剔除最大变化 0.167799。
- validation q_norm 早晚 cosine 日期均值 -0.087278，负余弦比例 0.550000，配对 20，逐日剔除最大变化 0.155215。
- test spatial_k 早晚 cosine 日期均值 0.329377，负余弦比例 0.240000，配对 25，逐日剔除最大变化 0.155052。
- validation spatial_k 早晚 cosine 日期均值 -0.006884，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.091880。
- test spatial_o 早晚 cosine 日期均值 0.264838，负余弦比例 0.280000，配对 25，逐日剔除最大变化 0.129393。
- validation spatial_o 早晚 cosine 日期均值 0.063830，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.111969。
- test spatial_q 早晚 cosine 日期均值 0.348299，负余弦比例 0.240000，配对 25，逐日剔除最大变化 0.167294。
- validation spatial_q 早晚 cosine 日期均值 0.018789，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.062793。
- test spatial_v 早晚 cosine 日期均值 0.304258，负余弦比例 0.240000，配对 25，逐日剔除最大变化 0.153817。
- validation spatial_v 早晚 cosine 日期均值 -0.028507，负余弦比例 0.500000，配对 20，逐日剔除最大变化 0.093511。

### 2h
- test ffn 早晚 cosine 日期均值 0.764635，负余弦比例 0.040000，配对 25，逐日剔除最大变化 0.087079。
- validation ffn 早晚 cosine 日期均值 0.687938，负余弦比例 0.050000，配对 20，逐日剔除最大变化 0.100747。
- test k_norm 早晚 cosine 日期均值 0.518749，负余弦比例 0.200000，配对 25，逐日剔除最大变化 0.133702。
- validation k_norm 早晚 cosine 日期均值 0.219441，负余弦比例 0.400000，配对 20，逐日剔除最大变化 0.045467。
- test q_norm 早晚 cosine 日期均值 0.518749，负余弦比例 0.200000，配对 25，逐日剔除最大变化 0.133702。
- validation q_norm 早晚 cosine 日期均值 0.219441，负余弦比例 0.400000，配对 20，逐日剔除最大变化 0.045467。
- test spatial_k 早晚 cosine 日期均值 0.481273，负余弦比例 0.200000，配对 25，逐日剔除最大变化 0.117682。
- validation spatial_k 早晚 cosine 日期均值 0.256422，负余弦比例 0.250000，配对 20，逐日剔除最大变化 0.046310。
- test spatial_o 早晚 cosine 日期均值 0.516637，负余弦比例 0.200000，配对 25，逐日剔除最大变化 0.111859。
- validation spatial_o 早晚 cosine 日期均值 0.367281，负余弦比例 0.250000，配对 20，逐日剔除最大变化 0.093447。
- test spatial_q 早晚 cosine 日期均值 0.328699，负余弦比例 0.320000，配对 25，逐日剔除最大变化 0.147995。
- validation spatial_q 早晚 cosine 日期均值 0.369160，负余弦比例 0.200000，配对 20，逐日剔除最大变化 0.084801。
- test spatial_v 早晚 cosine 日期均值 0.523798，负余弦比例 0.200000，配对 25，逐日剔除最大变化 0.113178。
- validation spatial_v 早晚 cosine 日期均值 0.345058，负余弦比例 0.250000，配对 20，逐日剔除最大变化 0.082250。

### day
- test ffn 早晚 cosine 日期均值 0.902628，负余弦比例 0.000000，配对 25，逐日剔除最大变化 0.021698。
- validation ffn 早晚 cosine 日期均值 0.940158，负余弦比例 0.000000，配对 20，逐日剔除最大变化 0.008284。
- test k_norm 早晚 cosine 日期均值 0.416739，负余弦比例 0.320000，配对 25，逐日剔除最大变化 0.268131。
- validation k_norm 早晚 cosine 日期均值 0.321318，负余弦比例 0.250000，配对 20，逐日剔除最大变化 0.171635。
- test q_norm 早晚 cosine 日期均值 0.416739，负余弦比例 0.320000，配对 25，逐日剔除最大变化 0.268131。
- validation q_norm 早晚 cosine 日期均值 0.321318，负余弦比例 0.250000，配对 20，逐日剔除最大变化 0.171635。
- test spatial_k 早晚 cosine 日期均值 0.351519，负余弦比例 0.240000，配对 25，逐日剔除最大变化 0.159324。
- validation spatial_k 早晚 cosine 日期均值 0.194088，负余弦比例 0.250000，配对 20，逐日剔除最大变化 0.119979。
- test spatial_o 早晚 cosine 日期均值 0.330691，负余弦比例 0.320000，配对 25，逐日剔除最大变化 0.119372。
- validation spatial_o 早晚 cosine 日期均值 0.370039，负余弦比例 0.200000，配对 20，逐日剔除最大变化 0.105400。
- test spatial_q 早晚 cosine 日期均值 0.429527，负余弦比例 0.280000，配对 25，逐日剔除最大变化 0.135849。
- validation spatial_q 早晚 cosine 日期均值 0.298968，负余弦比例 0.300000，配对 20，逐日剔除最大变化 0.154450。
- test spatial_v 早晚 cosine 日期均值 0.365547，负余弦比例 0.240000，配对 25，逐日剔除最大变化 0.168787。
- validation spatial_v 早晚 cosine 日期均值 0.334249，负余弦比例 0.200000，配对 20，逐日剔除最大变化 0.109675。

## 复核

路径相对本轮目录。

- 样本（CPU2 归档 `manifests/`）
- 逐目标配对（CPU2 归档 `pairs/`）
- 梯度（CPU2 归档 `gradients/`）
- 任务汇总（CPU2 归档 `tasks/`）
- 提交清单（CPU2 归档 `COMMIT_MANIFEST.json`）

主指标是反归一化的 projected inflow MAE。raw inflow 和其他三状态在配对 CSV 里。梯度主损失是同一单位的 projected inflow MAE；原训练损失的 cosine 在梯度任务 JSON 的 training_loss_morning_evening。

[查找本批原件和旧提交](../../../../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
