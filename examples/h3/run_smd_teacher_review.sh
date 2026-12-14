#!/usr/bin/env bash
# Decode the saved teacher endpoints for inspection; training uses latent trajectories.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/references-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$study/teacher-decodes"
for index in 0 1 2 3 4 5; do
  half=b
  if [[ "$index" == 0 || "$index" == 1 || "$index" == 4 ]]; then half=a; fi
  CUDA_VISIBLE_DEVICES=0 "$root/.venv/bin/python" examples/h3/decode.py \
    --comfy "$root/ComfyUI" --sample "$study/native50-training-$half/sample-$index.pt" \
    --output "$study/teacher-decodes/decoded-$index" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    > "$study/teacher-decodes/decode-$index.log" 2>&1
done
"$root/.venv/bin/python" examples/h3/build_teacher_review.py --root "$root" \
  --training "${H3_RECOVERY_TRAINING:-$study/training-int8}" --output "$study/teacher-review"
touch "$study/teacher-review-complete"
