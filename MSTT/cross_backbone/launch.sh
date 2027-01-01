#!/usr/bin/env bash
# Invoke from this worktree in the machine's TrafficFlow environment.
set -euo pipefail
export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"
cd "$TRAFFICFLOW_CODE_ROOT"
[[ $(hostname -s) == gpu4 && $(git branch --show-current) == exp/mstt-observation-model && -f data_root.py ]]
[[ -d "$TRAFFICFLOW_DATA_ROOT" && -d "$TRAFFICFLOW_TMP_ROOT/trafficflow/control/gpu_uuid_locks" ]]
read -r source type mount options < <(findmnt -n -T "$TRAFFICFLOW_OUTPUT_ROOT" -o SOURCE,FSTYPE,TARGET,OPTIONS)
configured=$(awk -v target="$mount" '$2 == target && $3 ~ /^nfs/ {print $1}' /etc/fstab)
[[ $type == nfs* && $source == "${configured/:data/:\/data}" && $mount == */cpu2Data ]]
[[ ,$options, == *,rw,* && -w "$TRAFFICFLOW_OUTPUT_ROOT" ]]
export TRAFFICFLOW_CPU2_MOUNT_SOURCE="$source" TRAFFICFLOW_CPU2_OUTPUT_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_DATA_ROOT="$TRAFFICFLOW_OUTPUT_ROOT"
export TRAFFICFLOW_BATCH_ID=xc26_cross4_20270101T0852Z
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
# Resolve scratch through the project's GPU4 policy. Keep the UUID lock root unchanged.
python_bin=$(command -v python)
scratch=$("$python_bin" -B -c 'import os, task_runtime as rt; print(rt.begin_task(os.environ["TRAFFICFLOW_BATCH_ID"]))')
export TMPDIR="$scratch/cache" TEMP="$scratch/cache" TMP="$scratch/cache"
export CUDA_CACHE_PATH="$scratch/cache/cuda" TORCH_HOME="$scratch/cache/torch" XDG_CACHE_HOME="$scratch/cache"
if [[ $1 == status ]]; then
    exec "$python_bin" -Bu -m MSTT.cross_backbone status
fi
[[ $1 == run || $1 == resume ]]
mkdir -p "$scratch/controllers"
log="$scratch/controllers/$(date -u +%Y%m%dT%H%M%S%N)_$1.log"
echo "$log"
exec "$python_bin" -Bu -m MSTT.cross_backbone "$@" >>"$log" 2>&1
