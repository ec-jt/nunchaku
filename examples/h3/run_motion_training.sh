#!/usr/bin/env bash
# Run in a new motion-aligned directory with the original hand-detail evidence.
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
mkdir "$study"
flock "$root/work/h3-gpu-phase.lock" env CUDA_VISIBLE_DEVICES=7 "$python" \
  examples/h3/cache_motion_windows.py --root "$root" > "$study/windows.log" 2>&1
bash examples/h3/run_motion_prefix.sh
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/prefix-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$python" examples/h3/motion_suffix.py --root "$root" > "$study/hidden.log" 2>&1
CUDA_VISIBLE_DEVICES=7 "$python" examples/h3/probe_motion.py --root "$root" \
  --output "$study/gate-v5" > "$study/gate-v5.log" 2>&1
"$python" examples/h3/train_motion.py --root "$root" --gate "$study/gate-v5" \
  --output "$study/training" > "$study/training.log" 2>&1
