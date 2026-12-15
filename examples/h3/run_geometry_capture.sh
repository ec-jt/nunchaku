#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/early-geometry"
mkdir "$study"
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
export H3_GEOMETRY_CAPTURE="$study/prefix"
mkdir "$H3_GEOMETRY_CAPTURE"
bash examples/h3/run_nunchux_fast.sh "$study/baseline" > "$study/prefix.log" 2>&1
touch "$study/prefix-complete"
