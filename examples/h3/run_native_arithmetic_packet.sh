#!/usr/bin/env bash
# Benchmark exact native rotary/transport fusion after the independent arithmetic study.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/native-arithmetic"
cd "$root/nunchaku"
while [[ ! -f "$study/serving-complete" ]]; do sleep 10; done
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
CUDA_VISIBLE_DEVICES=0 "$root/.venv/bin/python" examples/h3/benchmark_arithmetic_kernels.py \
  --root "$root" --output "$study/kernel-timing.json" > "$study/kernel-timing.log" 2>&1
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_REPEATS=3 H3_SAVE_MEDIA=1 H3_ARITHMETIC_IMPLEMENTATION=fused H3_ARITHMETIC_MODE=both
export H3_ATTENTION=vc
for arm in fp4-vc-both-opening fp4-vc-both-packet fp4-vc-both-closing; do
  export H3_QKV_FUSION=off H3_INDICES=3,4
  if [[ "$arm" == *packet ]]; then export H3_QKV_FUSION=arithmetic H3_INDICES=1,2,3,4; fi
  bash examples/h3/run_nunchux_fast.sh "$study/$arm" > "$study/$arm.log" 2>&1
done
touch "$study/packet-complete"
