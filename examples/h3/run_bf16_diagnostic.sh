#!/usr/bin/env bash
# Untimed quality controls; capacity sharding is not a serving latency benchmark.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
output="${1:?new output directory}"
mode="${H3_BF16_MODE:-base}"
[[ "$mode" == base || "$mode" == pdd ]] || exit 2
test ! -e "$output"
mkdir -p "$output"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export CUDA_VISIBLE_DEVICES="${H3_QUALITY_DEVICES:-0,1}" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export H3_MLP_FUSION=off H3_QKV_FUSION=off
indices="${H3_QUALITY_INDICES:-3,4}"
IFS=',' read -r -a selected <<< "$indices"
steps=50
extra=()
if [[ "$mode" == pdd ]]; then
  steps=8
  extra+=(--pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"
          --pdd-time-embedder "$root/models/pdd/time_embedder.safetensors")
fi
python examples/h3/runtime.py generate --comfy "$root/ComfyUI" \
  --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  --conditioning "${H3_QUALITY_CONDITIONING:-$root/artifacts/conditioning.pt}" \
  --devices 0,1 --width 1344 --height 768 --frames 124 --steps "$steps" \
  --indices "$indices" "${extra[@]}" --output "$output/latents" > "$output/denoise.log" 2>&1
for index in "${selected[@]}"; do
  python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$output/latents/sample-$index.pt" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --output "$output/decoded-$index" > "$output/decode-$index.log" 2>&1
done
