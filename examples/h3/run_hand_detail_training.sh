#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/hand-detail"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/curation.json"
test -f "$study/teacher-decodes-complete"
test -f "$study/decoder-contract/result.json"
test -f "$study/decoder-perceptual-contract/result.json"
test -f "$study/perceptual-contract.json"
test -f "$study/preview-alignment.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
export H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
"$root/.venv/bin/python" examples/h3/train_hand_detail.py --root "$root" \
  --curation "$study/curation.json" --arm decoded --iterations 1 --contract-only \
  --output "$study/gradient-contract" > "$study/gradient-contract.log" 2>&1
for arm in latent decoded; do
  "$root/.venv/bin/python" examples/h3/train_hand_detail.py --root "$root" \
    --curation "$study/curation.json" --arm "$arm" --iterations 48 --lr 0.0001 \
    --output "$study/training-$arm" > "$study/training-$arm.log" 2>&1
done
touch "$study/training-complete"
