#!/usr/bin/env bash
# Original uncompressed H3, no PDD; quality control, not serving latency.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
output="${1:?new output directory}"
test ! -e "$output"
mkdir -p "$output"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export CUDA_VISIBLE_DEVICES="${H3_QUALITY_DEVICES:-0,1,2,3}" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
indices="${H3_QUALITY_INDICES:-1,2,3,4}"
IFS=',' read -r -a selected <<< "$indices"
python examples/h3/native_bf16_control.py --model "$root/models/native-diffusers" \
  --base-evaluations 50 --devices 4 --indices "$indices" \
  --conditioning "$root/artifacts/bf16-quality/original-conditioning.pt" \
  --output "$output/latents" > "$output/denoise.log" 2>&1
for index in "${selected[@]}"; do
  python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$output/latents/sample-$index.pt" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --output "$output/decoded-$index" > "$output/decode-$index.log" 2>&1
done
touch "$output/complete"
