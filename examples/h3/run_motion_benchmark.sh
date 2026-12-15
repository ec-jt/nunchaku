#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
variant="${H3_MOTION_EXPERIMENT:-aligned}"
[[ "$variant" == aligned || "$variant" == energy || "$variant" == pose ]] || exit 2
study="$root/artifacts/motion-$variant"
if [[ "$variant" == pose ]]; then
  study="$root/artifacts/pose-qat"
  test ! -e "$study/serving"
fi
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
python="$root/.venv/bin/python"
run="$study/training"
test -f "$run/selection.json"
iteration=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_trained_iteration"])' "$run/selection.json")
export H3_MOTION_FACTORS="$run/factors-$iteration.pt"
test -f "$H3_MOTION_FACTORS"
export H3_CONDITIONING="$study/requests.pt" H3_REPEATS=1
H3_INDICES=$("$python" examples/h3/prepare_motion_requests.py --root "$root")
export H3_INDICES
export H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
  --format=csv -l 1 > "$study/links.csv" &
pcie_pid=$!
trap 'kill "$pcie_pid" 2>/dev/null || true; wait "$pcie_pid" 2>/dev/null || true' EXIT
bash examples/h3/run_nunchux_fast.sh "$study/serving" > "$study/serving.log" 2>&1
touch "$study/benchmark-complete"
