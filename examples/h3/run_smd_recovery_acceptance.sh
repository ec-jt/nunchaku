#!/usr/bin/env bash
# CPU evidence collection after timed GPU benchmarks and reference renders.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
training="${H3_RECOVERY_TRAINING:-$study/training-int8}"
test -f "$study/recovery-benchmark-complete"
test -f "$study/references-complete"
test -f "$study/final32-benchmark-complete"
cd "$root/nunchaku"
if [[ ! -f "$study/teacher-review-complete" ]]; then bash examples/h3/run_smd_teacher_review.sh; fi
test -f "$study/teacher-review/manifest.json"
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
python="$root/.venv/bin/python"
"$python" examples/h3/audit_recovery_targets.py --root "$root" --output "$study/targets-audit.json"
"$python" examples/h3/audit_student_serving.py --root "$root" --study "$study" \
  --arms recovery-control-opening,recovery-candidate,recovery-control-closing \
  --output "$study/recovery-serving-audit.json"
"$python" examples/h3/audit_student_serving.py --root "$root" --study "$study" \
  --arms recovery-candidate-secondary --seed-base 2000 --output "$study/recovery-secondary-audit.json"
"$python" examples/h3/audit_smd_recovery.py --root "$root" --training "$training" \
  --output "$study/recovery-audit.json"
"$python" examples/h3/audit_student_serving.py --root "$root" --study "$study" \
  --arms recovery-final32,recovery-final32-control-closing --output "$study/recovery-final32-serving-audit.json"
"$python" examples/h3/audit_student_serving.py --root "$root" --study "$study" \
  --arms recovery-final32-secondary --seed-base 2000 --output "$study/recovery-final32-secondary-audit.json"
"$python" examples/h3/audit_smd_recovery.py --root "$root" --training "$training" \
  --checkpoint "$training/export-32" --primary-arm recovery-final32 --secondary-arm recovery-final32-secondary \
  --opening-arm recovery-control-closing --closing-arm recovery-final32-control-closing \
  --output "$study/recovery-final32-audit.json"
clips=(); speech=()
for arm in recovery-candidate recovery-candidate-secondary recovery-final32 recovery-final32-secondary; do
  for number in 0 3 6 9; do clips+=("$study/$arm/pipeline-$number.mp4"); done
  for number in 3 6; do speech+=("$study/$arm/pipeline-$number.mp4"); done
done
for count in 1 2; do
  clips+=("$study/smd8-ref2va/decoded-$count/video.mp4" "$study/vdn-ref2va-like/refs-$count.mp4")
done
for index in 0 1 2 3 4 5; do clips+=("$study/teacher-decodes/decoded-$index/video.mp4"); done
for index in 2 5; do speech+=("$study/teacher-decodes/decoded-$index/video.mp4"); done
"$python" examples/h3/audit_media_acceptance.py --videos "${clips[@]}" --output "$study/recovery-media.json"
"$python" examples/h3/audit_media_acceptance.py --videos "${speech[@]}" --asr \
  --cache "$root/work/hf-cache/hub" --output "$study/recovery-speech.json" > "$study/recovery-speech.log" 2>&1 &
speech_pid=$!
"$python" examples/h3/audit_lipsync.py --source "$root/work/syncnet-acceptance" \
  --dependencies "$root/work/syncnet-deps" --videos "${speech[@]}" --output "$study/recovery-lipsync" \
  > "$study/recovery-lipsync.log" 2>&1
wait "$speech_pid"
"$python" examples/h3/prepare_smd_recovery_review.py --root "$root" --output "$study/recovery-review-spec.json" \
  --candidate-primary recovery-candidate --candidate-secondary recovery-candidate-secondary --include-references \
  --training "$training" --final-primary recovery-final32 --final-secondary recovery-final32-secondary
"$python" examples/h3/build_motion_review.py --spec "$study/recovery-review-spec.json" \
  --output "$study/recovery-review"
touch "$study/recovery-acceptance-complete"
