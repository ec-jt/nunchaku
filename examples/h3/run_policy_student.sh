#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/on-policy"
mode=${1:?capture or benchmark}
unset H3_POLICY_WEIGHTS H3_POLICY_ROLLOUT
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
if [[ "$mode" == capture ]]; then
  j=${2:?iteration}
  [[ "$j" =~ ^[012]$ ]]
  if ((j > 0)); then
    export H3_POLICY_WEIGHTS="$study/fit-$j/head.pt"
    test -f "$H3_POLICY_WEIGHTS"
  fi
  export H3_POLICY_ROLLOUT="$study/rollout-$j"
  export H3_CONDITIONING="$root/artifacts/hand-detail/conditioning.pt" H3_SEED_BASE=6100
  export H3_INDICES=0,2,5,6,8,9,10 H3_REPEATS=1
  export H3_STABLE_LOWRANK=1 H3_TRANSPORT=int8_ipc_events H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
  export H3_IPC_HOST_BARRIER=posix H3_IPC_ALLGATHER=1 H3_IPC_PARALLEL=0
  export H3_VC_BUILD="$root/work/h3-vc-sm120-v5" H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
  mkdir "$H3_POLICY_ROLLOUT"
  bash examples/h3/run_runtime_comparison.sh sp7 768 denoise "$study/capture-$j" > "$study/capture-$j.log" 2>&1
  touch "$study/capture-$j-complete"
  exit 0
fi
test "$mode" = benchmark
test -f "$study/training-complete"
export H3_MOTION_EXPERIMENT=policy
python="$root/.venv/bin/python"
run="$study/training"
test -f "$run/selection.json"
iteration=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_trained_iteration"])' "$run/selection.json")
export H3_POLICY_WEIGHTS="$run/head-$iteration.pt"
test -f "$H3_POLICY_WEIGHTS"
export H3_CONDITIONING="$study/requests.pt" H3_REPEATS=1
H3_INDICES=$("$python" examples/h3/prepare_motion_requests.py --root "$root")
export H3_INDICES
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
  --format=csv -l 1 > "$study/links.csv" &
pcie_pid=$!
trap 'kill "$pcie_pid" 2>/dev/null || true; wait "$pcie_pid" 2>/dev/null || true' EXIT
bash examples/h3/run_nunchux_fast.sh "$study/serving" > "$study/serving.log" 2>&1
touch "$study/benchmark-complete"
