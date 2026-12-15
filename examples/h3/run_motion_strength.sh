#!/usr/bin/env bash
# Validate smaller steps toward the trained factors on the cached selection inputs.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-aligned"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
export H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
python="$root/.venv/bin/python"
exec 9>"$root/work/h3-gpu-phase.lock"
flock -w 1800 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test -f "$study/references-complete"
"$python" examples/h3/audit_motion_strength.py --root "$root" > "$study/strength.log" 2>&1
