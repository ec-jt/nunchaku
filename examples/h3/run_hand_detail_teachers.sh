#!/usr/bin/env bash
# Generate candidate labels; no training is permitted before visual curation.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/hand-detail"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
mkdir -p "$study"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
"$root/.venv/bin/python" examples/h3/prepare_conditioning.py \
  --comfy "$root/ComfyUI" \
  --encoder /mnt/nvme2/comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --dtype bfloat16 --prompts examples/h3/hand_detail_prompts.json --training-count 8 \
  --output "$study/conditioning.pt" > "$study/conditioning.log" 2>&1
run_teacher() {
  local devices="$1" indices="$2" name="$3"
  CUDA_VISIBLE_DEVICES="$devices" "$root/.venv/bin/python" examples/h3/student_quality_control.py \
    --model "$root/models/native-diffusers" --arm native50 \
    --conditioning "$study/conditioning.pt" --indices "$indices" --seed-base 6100 \
    --capture-eight-step-targets --devices 3 --output "$study/$name" > "$study/$name.log" 2>&1
}
run_teacher 0,1,2 0,1,2,3,8,9 native50-a & first=$!
run_teacher 3,4,5 4,5,6,7,10,11 native50-b & second=$!
status=0
for worker in "$first" "$second"; do wait "$worker" || status=1; done
test "$status" = 0
touch "$study/teachers-complete"
decode_group() {
  local device="$1" name="$2"; shift 2
  for index in "$@"; do
    CUDA_VISIBLE_DEVICES="$device" "$root/.venv/bin/python" examples/h3/decode.py \
      --comfy "$root/ComfyUI" --sample "$study/$name/sample-$index.pt" \
      --output "$study/teacher-decodes/decoded-$index" \
      --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
      --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
      > "$study/teacher-decodes/decode-$index.log" 2>&1
  done
}
mkdir -p "$study/teacher-decodes"
decode_group 0 native50-a 0 1 2 & first=$!
decode_group 2 native50-a 3 8 9 & second=$!
decode_group 4 native50-b 4 5 6 & third=$!
decode_group 6 native50-b 7 10 11 & fourth=$!
status=0
for worker in "$first" "$second" "$third" "$fourth"; do wait "$worker" || status=1; done
test "$status" = 0
touch "$study/teacher-decodes-complete"
