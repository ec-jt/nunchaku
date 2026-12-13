#!/usr/bin/env bash
# Untimed CPU diagnostics; not a listening or perceptual acceptance substitute.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
test -f "$study/transport-complete"
cd "$root/nunchaku"
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
clips=(); speech=()
for arm in lossless-primary lossless-secondary; do
  for number in 0 3 6 9; do clips+=("$study/$arm/pipeline-$number.mp4"); done
  for number in 3 6; do speech+=("$study/$arm/pipeline-$number.mp4"); done
done
"$root/.venv/bin/python" examples/h3/audit_media_acceptance.py --videos "${clips[@]}" \
  --output "$study/transport-media.json" > "$study/transport-media.log" 2>&1
"$root/.venv/bin/python" examples/h3/audit_media_acceptance.py --videos "${speech[@]}" --asr \
  --cache "$root/work/hf-cache/hub" --output "$study/transport-speech.json" \
  > "$study/transport-speech.log" 2>&1 &
speech_pid=$!
"$root/.venv/bin/python" examples/h3/audit_lipsync.py --source "$root/work/syncnet-acceptance" \
  --dependencies "$root/work/syncnet-deps" --videos "${speech[@]}" --output "$study/transport-lipsync" \
  > "$study/transport-lipsync.log" 2>&1
wait "$speech_pid"
touch "$study/transport-media-complete"
