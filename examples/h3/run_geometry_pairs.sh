#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/early-geometry"
test -f "$study/prefix-complete"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export H3_SMD_ROOT="$root/models/smd8-t2va"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2" H3_ARITHMETIC_MODE=both
export H3_ATTENTION=vc H3_SAVE_MEDIA=1
export H3_QKV_FUSION=off H3_HEAD_CHUNK=4 H3_PIPELINE_SCHEDULE=grouped
export H3_ATTENTION_PIPELINE=overlap H3_OVERLAP_COPY=peer_enabled
export H3_MLP_FUSION=native H3_RETURN_FUSION=1
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8
export H3_CONDITIONING="$root/artifacts/hand-detail/conditioning.pt" H3_SEED_BASE=6100
export H3_INDICES=0,2,5,6,8,9,10 H3_REPEATS=1
export H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32"
export H3_GEOMETRY_PAIRS="$study/pairs"
export H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
export H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0
export H3_VC_BUILD="$root/work/h3-vc-sm120-v5" H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
mkdir "$H3_GEOMETRY_PAIRS"
bash examples/h3/run_runtime_comparison.sh sp7 768 denoise "$study/forced" > "$study/forced.log" 2>&1
touch "$study/forced-complete"
