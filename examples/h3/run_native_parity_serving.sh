#!/usr/bin/env bash
# Paired cache timings, after capacity controls/replay have released every GPU.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/native-parity"
cd "$root/nunchaku"
exec 9>"$root/work/h3-gpu-phase.lock"
flock -n 9
for arm in current exact separate both; do test -f "$study/$arm/complete"; done
test -f "$study/block-replay.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_REPEATS=3 H3_SAVE_MEDIA=1
for arm in fp4-vc-current fp4-vc-exact fp4-hybrid-current fp4-hybrid-exact fp4-vc-closing; do
  export H3_ATTENTION=vc H3_INDICES=1,2,3,4
  if [[ "$arm" == *hybrid* ]]; then export H3_ATTENTION=sol-vc H3_INDICES=3,4; fi
  if [[ "$arm" == *closing ]]; then export H3_INDICES=3,4; fi
  unset H3_EXACT_ADALN_PATH
  if [[ "$arm" == *exact ]]; then export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"; fi
  bash examples/h3/run_nunchux_fast.sh "$study/$arm" > "$study/$arm.log" 2>&1
done
touch "$study/serving-complete"
