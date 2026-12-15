#!/usr/bin/env bash
# Requires the locked pairs and validation prefixes from run_motion_training.sh.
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
out="$root/artifacts/motion-energy"
mkdir "$out"
ln -s "$study/baseline" "$out/baseline"
ln -s "$study/gate-v5" "$out/gate-v5"
if [[ ! -f "$study/energy-gate.json" ]]; then
  CUDA_VISIBLE_DEVICES="" "$python" examples/h3/probe_motion_energy.py --root "$root" --output "$study/energy-gate.json"
fi
exec 9>"$root/work/h3-gpu-phase.lock"
flock -w 1800 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
"$python" examples/h3/train_motion.py --root "$root" --gate "$study/gate-v5" \
  --energy-gate "$study/energy-gate.json" --output "$out/training" > "$out/training.log" 2>&1
