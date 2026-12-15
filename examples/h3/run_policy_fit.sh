#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/on-policy"
j=${1:?round}
[[ "$j" =~ ^[01]$ ]]
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/teacher-$j-complete" && test -f "$study/capture-$j-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=7 "$root/.venv/bin/python" examples/h3/train_policy.py --root "$root" --iteration "$j" > "$study/fit-$((j+1)).log" 2>&1
