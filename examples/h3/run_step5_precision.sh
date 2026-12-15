#!/usr/bin/env bash
# Matched diagnostic only. No edits to the serving preset or reference models.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
cd "$root/nunchaku"
study="$root/artifacts/step5-precision"
test -f "$root/artifacts/rollout-loss/layers.json"
test -f "$root/models/smd8-t2va-fused/transformer/diffusion_pytorch_model.safetensors.index.json"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir -p "$study"
test ! -e "$study/precision.json"
export H3_STEP5_PRECISION="$study"
export H3_SMD_ROOT="$root/models/smd8-t2va" H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2" H3_ARITHMETIC_MODE=both
export H3_ATTENTION=vc H3_QKV_FUSION=off H3_MLP_FUSION=native H3_RETURN_FUSION=1
export H3_HEAD_CHUNK=4 H3_PIPELINE_SCHEDULE=grouped H3_ATTENTION_PIPELINE=overlap H3_OVERLAP_COPY=peer_enabled
export H3_TRANSPORT=int8_ipc_events H3_QKV_PACKET_PRECISION=bf16 H3_RETURN_PACKET_PRECISION=bf16
export H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0
export H3_CONDITIONING="$root/artifacts/hand-detail/conditioning.pt" H3_SEED_BASE=6100 H3_INDICES=0 H3_REPEATS=1
export H3_STABLE_LOWRANK=1 H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
export H3_VC_BUILD="$root/work/h3-vc-sm120-v5" H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
bash examples/h3/run_runtime_comparison.sh sp7 768 denoise "$study/check" > "$study/run.log" 2>&1
test -s "$study/precision.json"
touch "$study/complete"
