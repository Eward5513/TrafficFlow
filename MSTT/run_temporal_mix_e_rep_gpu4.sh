#!/usr/bin/env bash
# Run from the configured GPU4 login shell. Do not source another machine's startup files.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export TRAFFICFLOW_CODE_ROOT="${TRAFFICFLOW_CODE_ROOT:-$(pwd -P)}"
: "${TRAFFICFLOW_DATA_ROOT:?set the mounted CPU2 input root}"
: "${TRAFFICFLOW_OUTPUT_ROOT:?set the canonical CPU2 output root}"
: "${TRAFFICFLOW_TMP_ROOT:?set the existing GPU4 scheduler root}"
: "${TRAFFICFLOW_BULK_ROOT:?set an existing CPU2 scratch directory}"
: "${TRAFFICFLOW_CPU2_CANONICAL:?set the verified CPU2 NFS server and canonical remote path}"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TRAFFICFLOW_BULK_ROOT" TMP="$TRAFFICFLOW_BULK_ROOT" TEMP="$TRAFFICFLOW_BULK_ROOT"
exec python -B -u -m MSTT.run_temporal_mix_e_rep_gpu4 "$@"
