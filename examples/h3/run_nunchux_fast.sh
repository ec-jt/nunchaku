#!/usr/bin/env bash
# Validated server137 preset: eight-step 768p, seven DiT/decoder GPUs + one auxiliary.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
export H3_MLP_FUSION="${H3_MLP_FUSION:-native}"
export H3_MLP_BUILD="${H3_MLP_BUILD:-$root/work/h3-fused-swiglu-v2}"
export H3_RETURN_FUSION="${H3_RETURN_FUSION:-1}" H3_QKV_FUSION="${H3_QKV_FUSION:-off}"
export H3_VC_BUILD="${H3_VC_BUILD:-$root/work/h3-vc-sm120-v5}"
export H3_VC_GROUPING="${H3_VC_GROUPING:-deterministic}" H3_VC_PREPROCESS=three
export H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events H3_ATTENTION="${H3_ATTENTION:-sol-vc}"
export H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0
export H3_ATTENTION_PIPELINE="${H3_ATTENTION_PIPELINE:-overlap}"
export H3_HEAD_CHUNK="${H3_HEAD_CHUNK:-4}" H3_PIPELINE_SCHEDULE="${H3_PIPELINE_SCHEDULE:-grouped}"
export H3_OVERLAP_COPY="${H3_OVERLAP_COPY:-peer_enabled}" H3_EXPORT="${H3_EXPORT:-nvenc}"
if [[ "$H3_EXPORT" == nvenc ]]; then
  export H3_POSTPROCESS="${H3_POSTPROCESS:-av}"
else
  export H3_POSTPROCESS="${H3_POSTPROCESS:-off}"
fi
exec bash "$(dirname "$0")/run_runtime_comparison.sh" sp7 768 resident "${1:?new output directory}"
