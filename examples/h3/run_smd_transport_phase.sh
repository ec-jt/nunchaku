#!/usr/bin/env bash
# Matched SP7 SMD8 packet-precision ablation; all other serving options fixed.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$study"
test ! -e "$study/transport-phase-started"
touch "$study/transport-phase-started"
cd "$root/nunchaku"
export H3_SMD_ROOT="$root/models/smd8-t2va"
export H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_ARITHMETIC_MODE=both H3_ATTENTION=vc H3_REPEATS=3 H3_INDICES=3,4,1,2 H3_SAVE_MEDIA=1
export H3_QKV_FUSION=off H3_HEAD_CHUNK=4 H3_PIPELINE_SCHEDULE=grouped
export H3_ATTENTION_PIPELINE=overlap H3_OVERLAP_COPY=peer_enabled
export H3_MLP_FUSION=native H3_RETURN_FUSION=1
run_arm() {
  local arm="$1" precision="$2" seed_base="$3"
  export H3_QKV_PACKET_PRECISION="$precision" H3_RETURN_PACKET_PRECISION="$precision"
  export H3_SEED_BASE="$seed_base"
  bash examples/h3/run_nunchux_fast.sh "$study/$arm" > "$study/$arm.log" 2>&1
}
run_arm int8-opening int8 1000
run_arm lossless-primary bf16 1000
run_arm lossless-secondary bf16 2000
run_arm int8-closing int8 1000
touch "$study/transport-complete"
