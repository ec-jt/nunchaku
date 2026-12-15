#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/early-geometry"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
export H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
python="$root/.venv/bin/python"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES=7
test -f "$study/forced-complete"
test -f "$study/preview/checks.json"
test -f "$study/gate.json"
"$python" examples/h3/train_geometry.py --root "$root" --output "$study/training" > "$study/training.log" 2>&1
touch "$study/training-complete"
