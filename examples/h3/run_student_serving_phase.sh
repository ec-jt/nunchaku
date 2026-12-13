#!/usr/bin/env bash
# Timed, exclusive full-MP4 controls. Never run concurrently with calibration.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/student-quality"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/smd-calibration-complete"
cd "$root/nunchaku"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_ATTENTION=vc H3_REPEATS=3 H3_INDICES=3,4,1,2 H3_SAVE_MEDIA=1 H3_SEED_BASE=1000
export H3_QKV_FUSION=off
baseline() (
  unset H3_SMD_ROOT
  export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
  export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8" H3_ARITHMETIC_MODE=port
  bash examples/h3/run_nunchux_fast.sh "$study/$1" > "$study/$1.log" 2>&1
)
baseline serving-pdd-opening
export H3_SMD_ROOT="$root/models/smd8-t2va"
export H3_SVDQ_DIT="$root/models/h3-smd-native-best-r32"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2" H3_ARITHMETIC_MODE=both
bash examples/h3/run_nunchux_fast.sh "$study/serving-smd" > "$study/serving-smd.log" 2>&1
H3_SEED_BASE=2000 H3_REPEATS=3 bash examples/h3/run_nunchux_fast.sh "$study/serving-smd-seed2" \
  > "$study/serving-smd-seed2.log" 2>&1
baseline serving-pdd-closing
touch "$study/serving-complete"
