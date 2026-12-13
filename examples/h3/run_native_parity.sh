#!/usr/bin/env bash
# Capacity-only BF16 ablations. Run serving timings separately on idle GPUs.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
arm="${1:?current, exact, separate, or both}"
output="${2:?new output directory}"
case "$arm" in current|exact|separate|both) ;; *) exit 2 ;; esac
test ! -e "$output"
mkdir -p "$output"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export CUDA_VISIBLE_DEVICES="${H3_QUALITY_DEVICES:-0,1}" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export H3_MLP_FUSION=off H3_QKV_FUSION=off
indices="${H3_QUALITY_INDICES:-1,2,3,4}"
IFS=',' read -r -a selected <<< "$indices"
extra=()
if [[ "$arm" == exact || "$arm" == both ]]; then
  extra+=(--exact-adaln-path "$root/models/h3-exact-adaln-pdd8")
fi
if [[ "$arm" == separate || "$arm" == both ]]; then
  extra+=(--pdd-adapter-mode separate)
fi
python examples/h3/runtime.py generate --comfy "$root/ComfyUI" \
  --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  --conditioning "$root/artifacts/bf16-quality/original-conditioning.pt" \
  --devices 0,1 --width 1344 --height 768 --frames 124 --steps 8 \
  --pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --pdd-time-embedder "$root/models/pdd/time_embedder.safetensors" \
  --indices "$indices" "${extra[@]}" --output "$output/latents" > "$output/denoise.log" 2>&1
for index in "${selected[@]}"; do
  python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$output/latents/sample-$index.pt" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --output "$output/decoded-$index" > "$output/decode-$index.log" 2>&1
done
touch "$output/complete"
