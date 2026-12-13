#!/usr/bin/env bash
# Untimed capacity-forward contract, then an eight-step quantized training pilot.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
contract="${H3_RECOVERY_CONTRACT:-$study/forward-contract}"
training="${H3_RECOVERY_TRAINING:-$study/training-int8}"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/teachers-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
export H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
"$root/.venv/bin/python" examples/h3/train_smd_recovery.py --root "$root" \
  --mode contract --packet-precision int8 --output "$contract" \
  > "$contract.log" 2>&1
# Do not silently train through a materially different serving forward.
"$root/.venv/bin/python" - "$contract/contract.json" <<'PY'
import json, sys
receipt = json.load(open(sys.argv[1]))
assert all(row["relative_l2"] < 1e-5 for row in receipt.values()), receipt
PY
"$root/.venv/bin/python" examples/h3/train_smd_recovery.py --root "$root" \
  --mode train --packet-precision int8 --iterations 32 --lr "${H3_RECOVERY_LR:-0.0002}" \
  --lr-mode "${H3_RECOVERY_LR_MODE:-relative-rms}" --output "$training" \
  > "$training.log" 2>&1
touch "$study/training-complete"
