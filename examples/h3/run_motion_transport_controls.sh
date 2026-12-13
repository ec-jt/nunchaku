#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
while [[ ! -f "$study/decoder-controls-complete" || ! -f "$study/packet-checks-complete" ]]; do sleep 5; done
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_ARITHMETIC_MODE=port H3_ATTENTION=vc H3_REPEATS=3 H3_INDICES=3,4 H3_SAVE_MEDIA=1
for arm in control-opening packets-bf16; do
 export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8
 if [[ "$arm" == packets-bf16 ]]; then export H3_QKV_PACKET_PRECISION=bf16 H3_RETURN_PACKET_PRECISION=bf16; fi
 bash examples/h3/run_nunchux_fast.sh "$study/$arm" > "$study/$arm.log" 2>&1
done
touch "$study/transport-controls-complete"
