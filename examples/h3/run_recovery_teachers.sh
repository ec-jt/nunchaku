#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/transport-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
"$root/.venv/bin/python" examples/h3/prepare_conditioning.py \
  --comfy "$root/ComfyUI" \
  --encoder /mnt/nvme2/comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --dtype bfloat16 --prompts examples/h3/recovery_prompts.json --training-count 4 \
  --output "$study/recovery-conditioning.pt" > "$study/conditioning.log" 2>&1
run_teacher() {
  local devices="$1" indices="$2" name="$3"
  CUDA_VISIBLE_DEVICES="$devices" "$root/.venv/bin/python" examples/h3/student_quality_control.py \
    --model "$root/models/native-diffusers" --arm native50 \
    --conditioning "$study/recovery-conditioning.pt" --indices "$indices" --seed-base 5100 \
    --capture-eight-step-targets --devices 4 --output "$study/$name" > "$study/$name.log" 2>&1
}
run_teacher 0,1,2,3 0,1,4 native50-training-a &
first=$!
run_teacher 4,5,6,7 2,3,5 native50-training-b &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
test "$status" = 0
touch "$study/teachers-complete"
