#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/ste-rollout"
mode=${1:?train or benchmark}
unset H3_STE_HEAD H3_ROLLOUT_HEAD H3_ROLLOUT_TRAIN H3_ROLLOUT_LAYERS
mkdir -p "$study"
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
export H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32"
export H3_STE_STUDY="$study"
if [[ "$mode" == train ]]; then
  test -f "$study/gate.json"
  test ! -e "$study/train-complete"
  export H3_CONDITIONING="$root/artifacts/hand-detail/conditioning.pt" H3_SEED_BASE=6100
  export H3_INDICES=0 H3_REPEATS=1
  export H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
  export H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0
  export H3_VC_BUILD="$root/work/h3-vc-sm120-v5" H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
  attempt=$(mktemp -d "$study/attempt-XXXXXX")
  bash examples/h3/run_runtime_comparison.sh sp7 768 denoise "$attempt/check" > "$study/$mode.log" 2>&1
  touch "$study/$mode-complete"
  exit 0
fi
test "$mode" = benchmark
test -f "$study/train-complete"
test -f "$study/training-complete"
export H3_MOTION_EXPERIMENT=ste
python="$root/.venv/bin/python"
CUDA_VISIBLE_DEVICES="" "$python" examples/h3/audit_ste.py --root "$root" --training-only
run="$study/training"
test -f "$run/selection.json"
iteration=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_trained_iteration"])' "$run/selection.json")
export H3_STE_HEAD="$run/head-$iteration.pt"
test -f "$H3_STE_HEAD"
export H3_CONDITIONING="$study/requests.pt" H3_REPEATS=1
H3_INDICES=$("$python" examples/h3/prepare_motion_requests.py --root "$root")
export H3_INDICES
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
  --format=csv -l 1 > "$study/links.csv" &
pcie_pid=$!
trap 'kill "$pcie_pid" 2>/dev/null || true; wait "$pcie_pid" 2>/dev/null || true' EXIT
bash examples/h3/run_nunchux_fast.sh "$study/serving" > "$study/serving.log" 2>&1
touch "$study/benchmark-complete"
