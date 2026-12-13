#!/usr/bin/env bash
# Own the GPU phase; capacity comparisons first, uncontended serving timings last.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/native-arithmetic"
cd "$root/nunchaku"
exec 9>"$root/work/h3-gpu-phase.lock"
flock -n 9
test -f "$study/block-replay.json"
while [[ ! -f "$study/native50-a/complete" || ! -f "$study/native50-b/complete" ]]; do
  sleep 10
done
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
pids=()
for spec in port:0,1 residual:2,3 qk:4,5 both:6,7; do
  mode="${spec%%:*}"
  H3_QUALITY_DEVICES="${spec#*:}" bash examples/h3/run_native_arithmetic_control.sh \
    "$mode" "$study/bf16-$mode" > "$study/bf16-$mode-job.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" == 0
touch "$study/capacity-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_REPEATS=3 H3_SAVE_MEDIA=1 H3_ARITHMETIC_IMPLEMENTATION=fused
for arm in fp4-vc-port fp4-vc-residual fp4-vc-qk fp4-vc-both fp4-hybrid-port fp4-hybrid-both fp4-vc-closing; do
  export H3_ATTENTION=vc H3_INDICES=1,2,3,4
  export H3_ARITHMETIC_MODE="${arm##*-}"
  if [[ "$arm" == *hybrid* ]]; then export H3_ATTENTION=sol-vc H3_INDICES=3,4; fi
  if [[ "$arm" == *closing ]]; then export H3_ARITHMETIC_MODE=port H3_INDICES=3,4; fi
  bash examples/h3/run_nunchux_fast.sh "$study/$arm" > "$study/$arm.log" 2>&1
done
touch "$study/serving-complete"
