#!/usr/bin/env bash
# CPU evidence processing starts only after uncontended GPU timing has finished.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/native-arithmetic"
cd "$root/nunchaku"
while [[ ! -f "$study/packet-complete" ]]; do sleep 10; done
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python="$root/.venv/bin/python"
"$python" examples/h3/audit_native_arithmetic.py --root "$root" --with-serving \
  --output "$study/audit.json" > "$study/audit.log" 2>&1
"$python" examples/h3/audit_native_arithmetic_packet.py --root "$root" \
  --output "$study/packet-audit.json" > "$study/packet-audit.log" 2>&1
"$python" examples/h3/build_bf16_review.py --root "$root" --native-arithmetic \
  --output "$study/review" > "$study/review.log" 2>&1
videos=()
for mode in port residual qk both; do
  videos+=("$study/bf16-$mode/decoded-1/video.mp4" "$study/bf16-$mode/decoded-4/video.mp4")
  videos+=("$study/fp4-vc-$mode/pipeline-1.mp4" "$study/fp4-vc-$mode/pipeline-10.mp4")
done
"$python" examples/h3/audit_media_acceptance.py --videos "${videos[@]}" --asr \
  --cache "$root/work/hf-cache/hub" --output "$study/media-audit.json" > "$study/media-audit.log" 2>&1
touch "$study/evidence-complete"
