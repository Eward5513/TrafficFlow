# MSTT temporal-channel and input-scaling audit

## Status

- A, temporal-channel intervention: complete for 30min, 1h, 2h, and day.
- B, raw-divisor versus Z-score road-time bins: not run. The fixed-divisor directories on disk do not yet have completed run metadata, so they are not scored.

The intervention sample is validation. Each seed is one observation-sampling realization, scored separately and then averaged with equal weight. The five seeds are not five training runs. Bias is prediction minus truth, in vehicles per 5-minute road slot.

## Where the channel is edited

The hooked tensor is the return of `blocks.0.temporal` at `MSTT/model/attention.py:94`, one line after the output projection at `MSTT/model/attention.py:93`. The return layout is `[B, T, N, 128]`. The last axis is the hidden channel. Channel 95 is that 0-based index.

`MSTTBlock.forward` at `MSTT/model/transformer_block.py:37` adds the residual after dropout: RMSNorm, temporal module, dropout, residual add. Eval mode makes that dropout an identity, which the dry-run checked. One forward calls the temporal module once. Removing the hook leaves the call count unchanged. The output-projection tensor inside the module is `[44992, 12, 128]` (`[B*N, T, 128]`), and the hooked tensor is `[32, 12, 1406, 128]`.

The reference mean and population variance come from every training window of sampling seed 43, reduced over windows, the 12 history steps, and the 1406 roads with a float64 Chan merge. The epoch-100 monitoring vector is the mean of per-probe channel variances. Those two estimators are reported side by side and are not interchangeable. Channel selection uses only the best-checkpoint training population variance. Channel 95 stays in the intervention list either way.

## Checkpoints

| Period | Run | Best epoch | Inflow MAE | Top1 | Population share | Epoch-100 probe share | Channel 95 rank | Epoch-100 rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30min | `20261202T200950_ac7cc312` | 69 | 2.239136 | 95 | 0.7338 | 0.7444 | 1 | 1 |
| 1h | `20261202T200950_f48640b8` | 73 | 2.212323 | 95 | 0.7354 | 0.7457 | 1 | 1 |
| 2h | `20261202T200950_ccb0c0f9` | 61 | 2.256428 | 95 | 0.7677 | 0.7814 | 1 | 1 |
| day | `20261202T200950_898c20e8` | 50 | 2.207504 | 95 | 0.8022 | 0.8002 | 1 | 1 |

Best epoch is the 1-based epoch number. The checkpoint index is one less. `best_checkpoint.pt` is the historical inflow-MAE winner. On every frequency the best-checkpoint population rank and the epoch-100 probe-mean rank both put channel 95 first. The shares differ because one is the training-set population variance and the other is the mean of probe variances. The no-hook replay matched the stored five-seed validation inflow MAE with a gap of 0.

## Paired inflow MAE, intervention minus no hook

Positive means the edited model has a larger validation inflow MAE. Each cell is the equal-weight mean of sampling seeds 42–46.

| Period | Role | Channel | alpha 0.5 | alpha 0 | alpha 0 hidden RMS | alpha 0 channel RMS |
| --- | --- | --- | --- | --- | --- | --- |
| 30min | top1 | 95 | 1.483080 | 3.646063 | 1.399388 | 15.8323 |
| 30min | top2 | 28 | 1.811425 | 4.040268 | 0.684037 | 7.7390 |
| 30min | ordinary | 77 | -0.000707 | -0.001402 | 0.030936 | 0.3500 |
| 30min | channel_95 | 95, same forward as top1 | 1.483080 | 3.646063 | 1.399388 | 15.8323 |
| 1h | top1 | 95 | 2.745492 | 5.316625 | 1.376549 | 15.5739 |
| 1h | top2 | 28 | 1.082430 | 3.283733 | 0.625709 | 7.0791 |
| 1h | ordinary | 84 | 0.000132 | 0.000440 | 0.033090 | 0.3744 |
| 1h | channel_95 | 95, same forward as top1 | 2.745492 | 5.316625 | 1.376549 | 15.5739 |
| 2h | top1 | 95 | 2.269941 | 4.605224 | 1.466034 | 16.5863 |
| 2h | top2 | 28 | 0.805634 | 2.648808 | 0.518169 | 5.8624 |
| 2h | ordinary | 119 | -0.000282 | -0.000270 | 0.031029 | 0.3510 |
| 2h | channel_95 | 95, same forward as top1 | 2.269941 | 4.605224 | 1.466034 | 16.5863 |
| day | top1 | 95 | 2.830755 | 5.065010 | 1.348267 | 15.2539 |
| day | top2 | 28 | 0.645737 | 2.533671 | 0.475447 | 5.3791 |
| day | ordinary | 113 | 0.000861 | 0.001848 | 0.029930 | 0.3386 |
| day | channel_95 | 95, same forward as top1 | 2.830755 | 5.065010 | 1.348267 | 15.2539 |

Setting channel 95 to its training mean raises inflow MAE by 30min +3.6461, 1h +5.3166, 2h +4.6052, day +5.0650. Channel 28, the second-variance channel at every frequency, also raises it, by 30min +4.0403, 1h +3.2837, 2h +2.6488, day +2.5337. The rank-64 channel moves the same MAE by 30min -0.0014, 1h +0.0004, 2h -0.0003, day +0.0018. Those ordinary-channel changes are small next to the top channels, and two frequencies go down while two go up.

## Where alpha = 0 moves the absolute inflow error

The location tables use the sum of absolute inflow errors, averaged with equal weight across the five seeds. Validation hour 00 has 4 windows per seed and each later hour has 48. Hour 00 is target slot 11, the first valid 12-step window. A bin with few slots can have a large MAE change and still contribute little, so the ranking below uses the summed absolute error.

| Period | Role | Largest increase | n | Sum-abs change | Largest decrease or smallest increase | n | Sum-abs change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30min | top1 hour | 17 | 67488 | 780587.7 | 00 | 5624 | 84.1 |
| 30min | top1 inflow | >=20 | 351752 | 5394334.0 | 1-4 | 275154 | -30569.0 |
| 30min | ordinary hour | 17 | 67488 | 643.8 | 09 | 67488 | -749.3 |
| 30min | ordinary inflow | >=20 | 351752 | 1419.6 | 10-19 | 193583 | -2030.0 |
| 1h | top1 hour | 17 | 67488 | 975036.5 | 00 | 5624 | 76.4 |
| 1h | top1 inflow | >=20 | 351752 | 7260057.5 | 1-4 | 275154 | -43261.5 |
| 1h | ordinary hour | 13 | 67488 | 629.0 | 07 | 67488 | -1184.6 |
| 1h | ordinary inflow | >=20 | 351752 | 943.2 | 10-19 | 193583 | -707.4 |
| 2h | top1 hour | 17 | 67488 | 896868.3 | 02 | 67488 | -840.6 |
| 2h | top1 inflow | >=20 | 351752 | 6540144.8 | 1-4 | 275154 | -56509.1 |
| 2h | ordinary hour | 11 | 67488 | 853.0 | 18 | 67488 | -487.6 |
| 2h | ordinary inflow | >=20 | 351752 | 1161.2 | 1-4 | 275154 | -1956.5 |
| day | top1 hour | 17 | 67488 | 952952.2 | 03 | 67488 | -352.1 |
| day | top1 inflow | >=20 | 351752 | 7049448.6 | 1-4 | 275154 | -53393.8 |
| day | ordinary hour | 17 | 67488 | 616.6 | 06 | 67488 | -121.7 |
| day | ordinary inflow | >=20 | 351752 | 1094.8 | 0 | 589079 | -788.8 |

Silencing channel 95 adds the most absolute inflow error in hour 17 and in the true-inflow bin of 20 or more, at every frequency. The 1–4 inflow bin moves the other way: its summed absolute error falls at every frequency. Hour 00 does not decide the hour ranking.

The ordinary channel is the population-variance rank closest to 64, with a smaller channel index winning a tie. Its hidden-vector RMS change is the measured size of the edit. A smaller RMS than the top channel follows from the smaller training variance and is not evidence that the ordinary channel has a distinct traffic meaning.

## Limits

- The scored prediction is the projected four-state output. The edit is applied to all 12 history steps because the flatten head reads every step. Metrics use the one target step.
- The mean used in the edit is the float64 training mean, cast to float32 inside the hook.
- alpha = 1 is the float32 form of `mu + (h - mu)`. The pre-specified acceptance bound is a maximum absolute prediction gap of 1e-3 vehicles and an inflow-MAE gap of 1e-5. The stored-replay bound is 1e-4 on inflow MAE.
- No test windows were read for selection or for the intervention.

## Raw-divisor runs seen on disk

| Dataset | Run | State |
| --- | --- | --- |
| variable_1h_p5_p15 | `20261203T015104_51792868` | best_checkpoint.pt present, run_metadata.json absent |
| variable_2h_p5_p15 | `20261203T015105_878d1414` | best_checkpoint.pt present, run_metadata.json absent |
| variable_30min_p5_p15 | `20261203T015103_c042916d` | best_checkpoint.pt present, run_metadata.json absent |
| variable_day_p5_p15 | `20261203T015106_4787c4ce` | best_checkpoint.pt present, run_metadata.json absent |

B starts only after each of the four frequencies has a finished run whose resolved config matches the fixed divisors `[1, 1, 1, 1, 2, 300]`, the shared gate, clip 50, training seed 43, and model seed 42.

## Rerun

```text
MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period 30min --device cuda:4
MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period 1h --device cuda:5
MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period 2h --device cuda:6
MSTT_NUM_THREADS=4 python3 analysis/mstt_temporal_channel_scaling_audit/run_channel_audit.py --period day --device cuda:7
python3 analysis/mstt_temporal_channel_scaling_audit/write_report.py
```

Use GPUs that are not already running the fixed-divisor training. Logs and the channel-stat cache stay under `xuancheng26/training_results_3s/audits/mstt_temporal_channel_scaling_audit/`. The script streams predictions and does not write a road-level NPZ.

[查找本批原件和旧提交](../AUDIT_REPORTS.md)。文中的表、清单与明细路径沿用旧版目录，恢复时请保持相同层级。
