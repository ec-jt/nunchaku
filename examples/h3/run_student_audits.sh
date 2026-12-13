#!/usr/bin/env bash
# CPU-only postchecks may overlap untimed acceptance, never the timed serving phase.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/student-quality"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
trap 'for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || true; done' EXIT
while [[ ! -f "$study/serving-complete" ]]; do sleep 5; done
python examples/h3/audit_student_serving.py --root "$root" \
  --arms serving-pdd-opening,serving-smd,serving-pdd-closing --output "$study/serving-audit.json" \
  > "$study/serving-audit.log" 2>&1 &
serving_pid=$!
python examples/h3/audit_student_serving.py --root "$root" --arms serving-smd-seed2 --seed-base 2000 \
  --output "$study/serving-seed2-audit.json" > "$study/serving-seed2-audit.log" 2>&1 &
seed2_pid=$!
# Request ordering is explicit in run_student_serving_phase.sh: 3,4,1,2 × three repeats.
speech=("$study/serving-smd/pipeline-3.mp4" "$study/serving-smd/pipeline-6.mp4"
        "$study/serving-smd-seed2/pipeline-3.mp4" "$study/serving-smd-seed2/pipeline-6.mp4"
        "$study/native50-seed2-a/decoded-1/video.mp4" "$study/native50-seed2-b/decoded-4/video.mp4")
python examples/h3/audit_lipsync.py --source "$root/work/syncnet-acceptance" \
  --dependencies "$root/work/syncnet-deps" --videos "${speech[@]}" --output "$study/serving-lipsync" \
  > "$study/serving-lipsync.log" 2>&1 &
lipsync_pid=$!
python examples/h3/audit_media_acceptance.py --videos "${speech[@]}" --asr --cache "$root/work/hf-cache/hub" \
  --output "$study/serving-speech-audit.json" > "$study/serving-speech-audit.log" 2>&1 &
speech_pid=$!
while [[ ! -f "$study/acceptance-renders-complete" ]]; do sleep 5; done
references=("$study/smd8-ref2va/decoded-1/video.mp4" "$study/smd8-ref2va/decoded-2/video.mp4"
            "$study/vdn-ref2va-like/refs-1.mp4" "$study/vdn-ref2va-like/refs-2.mp4")
python examples/h3/audit_media_acceptance.py --videos "${references[@]}" --asr --cache "$root/work/hf-cache/hub" \
  --output "$study/reference-media-audit.json" > "$study/reference-media-audit.log" 2>&1 &
reference_media_pid=$!
python examples/h3/audit_lipsync.py --source "$root/work/syncnet-acceptance" \
  --dependencies "$root/work/syncnet-deps" --videos "${references[@]}" --output "$study/reference-lipsync" \
  > "$study/reference-lipsync.log" 2>&1 &
reference_lipsync_pid=$!
python examples/h3/audit_student_precision.py --root "$root" --output "$study/precision-audit.json" \
  > "$study/precision-audit.log" 2>&1
wait "$serving_pid"
wait "$seed2_pid"
python examples/h3/prepare_student_review.py --root "$root" --output "$study/review-spec.json"
python examples/h3/build_motion_review.py --spec "$study/review-spec.json" --output "$study/review"
mapfile -t videos < <(python - "$study/review-spec.json" <<'PY'
import json, sys
spec = json.load(open(sys.argv[1]))
print("\n".join(dict.fromkeys(c["source"] for g in spec["groups"] for c in g["clips"])))
PY
)
python examples/h3/audit_media_acceptance.py --videos "${videos[@]}" --output "$study/full-media-audit.json" \
  > "$study/full-media-audit.log" 2>&1
python - "$study/full-media-audit.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["rows"]
assert len(rows) == 56
for row in rows:
    assert (row["frames"], row["size"], row["fps"]) == (124, [1344, 768], 24)
    assert row["stereo"] and row["audio_finite"] and row["video_timestamps_uniform"]
print(json.dumps({"all_media_checked": len(rows)}))
PY
for pid in "$lipsync_pid" "$speech_pid" "$reference_media_pid" "$reference_lipsync_pid"; do wait "$pid"; done
touch "$study/audits-complete"
