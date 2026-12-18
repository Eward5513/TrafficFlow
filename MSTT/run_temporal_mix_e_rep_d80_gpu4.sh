#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_temporal_mix_e_rep_gpu4.sh" --d80 "$@"
