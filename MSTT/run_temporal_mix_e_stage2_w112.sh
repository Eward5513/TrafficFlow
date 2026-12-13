#!/usr/bin/env bash
# GPU3 host wrapper. Only all/resume detach, all other commands stay in the foreground.
set -euo pipefail
umask 077
export TRAFFICFLOW_CODE_ROOT=/mnt/gpu2Data/tzhang174/worktrees/gpu3
export TRAFFICFLOW_TMP_ROOT=/data/tzhang174/trafficflow-local
export TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_TMP_ROOT/input/TrafficFlow"
export TRAFFICFLOW_OUTPUT_ROOT="$TRAFFICFLOW_DATA_ROOT"
cd "$TRAFFICFLOW_CODE_ROOT"
python_bin=/mnt/gpu2Data/tzhang174/env/trafficflow/bin/python
batch=gpu3-stage2-nid32-st24-pe8-d112
control="$TRAFFICFLOW_TMP_ROOT/trafficflow/control/mstt_temporal_mix_e_stage2_w112/$batch"
mode=${1:-all}
if (( $# )); then shift; fi
command=("$python_bin" -u -m MSTT.run_temporal_mix_e_stage2_w112 "$mode" --batch-id "$batch")
case "$mode" in
    all)
        command+=(--source-archive-root /mnt/cpu2Data/tzhang174/TrafficFlow
                  --gpus 0,1 --poll-seconds 15 --cpu-budget 64
                  --train-slots-per-card 1 --train-threads 8 --prepare-threads 8
                  --static-workers 8 --static-threads 6 --prediction-workers 8 --prediction-threads 6
                  --gpu-audit-slots-per-card 2 --gpu-audit-threads 8 --gpu-audit-batch-size 1 --report-threads 4)
        ;;
    resume) ;;
    *) exec "${command[@]}" "$@" ;;
esac
mkdir -p "$control"
log="$control/controller-$(date +%Y%m%dT%H%M%S)-$$.log"
nohup setsid "${command[@]}" "$@" </dev/null >>"$log" 2>&1 &
printf 'launcher=%s\ncontroller_pid=%s/controller.pid\nlog=%s\n' "$!" "$control" "$log"
