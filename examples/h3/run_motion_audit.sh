#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="${H3_REFERENCE_STUDY:-$root/artifacts/motion-aligned}"
cd "$root/nunchaku"
python="$root/.venv/bin/python"
export HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
status=0
if [[ "$1" == "references" ]]; then
  test -f "$study/references-complete"
  "$python" examples/h3/audit_motion_references.py --root "$root" || status=1
  "$python" examples/h3/build_motion_review.py --spec "$study/ref-spec.json" --output "$study/reference-review"
  exit "$status"
fi
test "$1" = serving
variant="${H3_MOTION_EXPERIMENT:-aligned}"
case "$variant" in
  aligned|energy) study="$root/artifacts/motion-$variant" ;;
  geometry) study="$root/artifacts/early-geometry" ;;
  policy) study="$root/artifacts/on-policy" ;;
  rollout) study="$root/artifacts/rollout-loss" ;;
  ste) study="$root/artifacts/ste-rollout" ;;
  pose) study="$root/artifacts/pose-qat" ;;
  *) exit 2 ;;
esac
test -f "$study/benchmark-complete"
"$python" examples/h3/audit_motion.py --root "$root" || status=1
if [[ "$variant" == rollout ]]; then
  "$python" examples/h3/audit_rollout.py --root "$root" || status=1
fi
if [[ "$variant" == ste ]]; then
  "$python" examples/h3/audit_ste.py --root "$root" || status=1
fi
"$python" examples/h3/audit_motion_checks.py "$study" || status=1
"$python" examples/h3/audit_motion_crops.py --root "$root"
if [[ "$variant" == aligned ]]; then
  "$python" examples/h3/analyze_motion_direction.py --root "$root"
  "$python" examples/h3/audit_motion_restoration.py --root "$root"
else
  "$python" examples/h3/compare_motion_losses.py --root "$root"
fi
"$python" examples/h3/prepare_motion_aligned_review.py --root "$root"
"$python" examples/h3/build_motion_review.py --spec "$study/review-spec.json" --output "$study/review"
"$python" examples/h3/audit_media_acceptance.py --videos "$study"/serving/pipeline-*.mp4 --output "$study/media.json"
mapfile -t speech < <("$python" - "$study" <<'PY'
import sys,json,pathlib
p=pathlib.Path(sys.argv[1])
for j,r in enumerate(json.loads((p/'requests.json').read_text())):
    if r['repeat']==0 and r['index'] in [1,4]:
        print(p/f'serving/pipeline-{j}.mp4')
PY
)
if [[ "$variant" == ste ]]; then
  test "${#speech[@]}" -eq 12
else
  test "${#speech[@]}" -eq 8
fi
"$python" examples/h3/audit_media_acceptance.py --videos "${speech[@]}" --asr --cache "$root/work/hf-cache/hub" \
  --output "$study/speech.json" > "$study/speech.log" 2>&1 &
pid=$!
"$python" examples/h3/audit_lipsync.py --source "$root/work/syncnet-acceptance" \
 --dependencies "$root/work/syncnet-deps" --videos "${speech[@]}" --output "$study/lipsync" > "$study/lipsync.log" 2>&1
wait "$pid"
exit "$status"
