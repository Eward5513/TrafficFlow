#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TRAFFICFLOW_CODE_ROOT="${TRAFFICFLOW_CODE_ROOT:-$(pwd -P)}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MSTT_NUM_THREADS=1
exec python -B -u -m analysis.mstt_temporal_mix_e_rep_audit.nidgen96.queue "$@"
