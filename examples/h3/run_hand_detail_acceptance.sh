#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/hand-detail"
test -f "$study/benchmark-complete"
test -f "$study/references-complete"
cd "$root/nunchaku"
export PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
python="$root/.venv/bin/python"
flock "$root/work/h3-gpu-phase.lock" env CUDA_VISIBLE_DEVICES=7 "$python" \
  examples/h3/audit_hand_detail_served_validation.py --root "$root" \
  --output "$study/served-selection-metric-audit.json" > "$study/served-selection-metric-audit.log" 2>&1
export CUDA_VISIBLE_DEVICES=""
"$python" examples/h3/audit_hand_detail_study.py --root "$root" --output "$study/training-and-validation-audit.json"
"$python" examples/h3/audit_hand_detail_pixels.py --root "$root" --output "$study/served-pixel-metrics.json" \
  > "$study/served-pixel-metrics.log" 2>&1
"$python" examples/h3/audit_student_serving.py --root "$root" --study "$study" \
  --arms control-opening,hand-latent,hand-decoded,control-closing --output "$study/serving-audit.json"
"$python" examples/h3/audit_student_serving.py --root "$root" --study "$study" \
  --arms hand-latent-secondary,hand-decoded-secondary --seed-base 2000 --output "$study/secondary-audit.json"
# A failed reference comparison must remain a failure, but the other export
# and independent media checks still supply useful diagnostics.
export_status=0
for arm in latent decoded; do
  "$python" examples/h3/audit_smd_recovery.py --root "$root" --study "$study" \
    --training "$study/training-$arm" --primary-arm "hand-$arm" --secondary-arm "hand-$arm-secondary" \
    --opening-arm control-opening --closing-arm control-closing \
    --prior-control "$root/artifacts/smd-qat/int8-opening" --output "$study/export-$arm-audit.json" || export_status=1
done
clips=(); speech=()
for arm in hand-latent hand-latent-secondary hand-decoded hand-decoded-secondary; do
  for number in 0 3 6 9; do clips+=("$study/$arm/pipeline-$number.mp4"); done
  for number in 3 6; do speech+=("$study/$arm/pipeline-$number.mp4"); done
done
for count in 1 2; do
  clips+=("$study/smd8-ref2va/decoded-$count/video.mp4" "$study/vdn-ref2va-like/refs-$count.mp4")
done
for index in {0..11}; do clips+=("$study/teacher-previews/decoded-$index/video.mp4"); done
speech+=("$study/teacher-previews/decoded-11/video.mp4")
for arm in control latent decoded; do
  for number in 0 1 2 3; do clips+=("$study/validation-$arm/pipeline-$number.mp4"); done
  speech+=("$study/validation-$arm/pipeline-3.mp4")
done
"$python" examples/h3/audit_media_acceptance.py --videos "${clips[@]}" --output "$study/media.json"
"$python" examples/h3/audit_media_acceptance.py --videos "${speech[@]}" --asr \
  --cache "$root/work/hf-cache/hub" --output "$study/speech.json" > "$study/speech.log" 2>&1 &
speech_pid=$!
"$python" examples/h3/audit_lipsync.py --source "$root/work/syncnet-acceptance" \
  --dependencies "$root/work/syncnet-deps" --videos "${speech[@]}" --output "$study/lipsync" \
  > "$study/lipsync.log" 2>&1
wait "$speech_pid"
"$python" examples/h3/prepare_hand_detail_review.py --root "$root" --output "$study/review-spec.json" \
  --validation-output "$study/validation-review-spec.json"
"$python" examples/h3/build_motion_review.py --spec "$study/review-spec.json" --output "$study/review"
"$python" examples/h3/build_motion_review.py --spec "$study/validation-review-spec.json" --output "$study/validation-review"
"$python" examples/h3/build_hand_teacher_review.py --root "$root" --output "$study/teacher-review"
touch "$study/media-review-complete"
if (( export_status )); then
  echo "Export audit failed. Review the per-arm diagnostics before accepting this run." >&2
  exit 1
fi
touch "$study/acceptance-complete"
