#!/usr/bin/env bash
# Validated server37 preset: eight-step 768p, seven DiT/decoder GPUs + one auxiliary.
set -euo pipefail
export H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events H3_ATTENTION=sol
exec bash "$(dirname "$0")/run_runtime_comparison.sh" sp7 768 resident "${1:?new output directory}"
