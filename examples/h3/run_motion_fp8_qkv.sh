#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
while [[ ! -f "$study/fp8-controls-complete" ]]; do sleep 5; done
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_ARITHMETIC_MODE=port H3_ATTENTION=vc H3_REPEATS=3 H3_INDICES=3,4 H3_SAVE_MEDIA=1
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8 H3_QKV_FUSION=off
export H3_BF16_PROJECTIONS_DIR="$root/models/h3-pdd-bf16-attention-controls"
export H3_BF16_PROJECTION_FAMILIES=attn.qkv_proj H3_PROJECTION_DTYPE=fp8 H3_CUDA_MEMORY_FRACTION=0.9
bash examples/h3/run_nunchux_fast.sh "$study/fp8-qkv" > "$study/fp8-qkv.log" 2>&1
unset H3_BF16_PROJECTIONS_DIR H3_BF16_PROJECTION_FAMILIES H3_PROJECTION_DTYPE
bash examples/h3/run_nunchux_fast.sh "$study/control-closing" > "$study/control-closing.log" 2>&1
touch "$study/fp8-qkv-controls-complete"
