#!/usr/bin/env bash
# Untimed quality controls. Both precisions use identical two-GPU layer placement,
# dense BF16 attention, full-precision layer transfers and the eight-step PDD grid.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
output="${1:?new output directory}"
test ! -e "$output"
mkdir -p "$output"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export CUDA_VISIBLE_DEVICES="${H3_QUALITY_DEVICES:-0,1}" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export H3_MLP_FUSION=off H3_QKV_FUSION=off H3_STABLE_LOWRANK=1
video_vae=/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors
audio_vae=/mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors
indices="${H3_QUALITY_INDICES:-3,4}"
IFS=',' read -r -a quality_indices <<< "$indices"
for precision in ${H3_QUALITY_PRECISIONS:-bf16 fp4}; do
  [[ "$precision" == bf16 || "$precision" == fp4 ]] || exit 2
  extra=()
  if [[ "$precision" == fp4 ]]; then
    extra+=(--quant-dir "$root/models/h3-svdq-fp4-r32" --svdq-dir "${H3_SVDQ_DIT:-$root/models/h3-pdd-full-svdq-r32}")
  fi
  python examples/h3/runtime.py generate --comfy "$root/ComfyUI" \
    --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
    --conditioning "${H3_QUALITY_CONDITIONING:-$root/artifacts/conditioning.pt}" \
    --pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
    --pdd-time-embedder "$root/models/pdd/time_embedder.safetensors" \
    --devices 0,1 --width 1344 --height 768 --frames 124 --steps 8 --indices "$indices" \
    "${extra[@]}" --output "$output/$precision" > "$output/$precision.log" 2>&1
  for index in "${quality_indices[@]}"; do
    for decoder in ${H3_QUALITY_DECODERS:-fp16 fp4}; do
      [[ "$decoder" == fp16 || "$decoder" == fp4 ]] || exit 2
      decode_extra=()
      if [[ "$decoder" == fp4 ]]; then
        decode_extra+=(--svdq-decoder "$root/models/h3-decoder-full-svdq-r32")
      fi
      python examples/h3/decode.py --comfy "$root/ComfyUI" \
        --sample "$output/$precision/sample-$index.pt" \
        --video-vae "$video_vae" --audio-vae "$audio_vae" "${decode_extra[@]}" \
        --output "$output/$precision-decoder-$decoder-p$index" \
        > "$output/$precision-decoder-$decoder-p$index.log" 2>&1
    done
    [[ -f "$output/$precision-decoder-fp16-p$index/decoded.pt" && -f "$output/$precision-decoder-fp4-p$index/decoded.pt" ]] || continue
    python examples/h3/compare_outputs.py \
      --reference-latents "$output/$precision/sample-$index.pt" \
      --candidate-latents "$output/$precision/sample-$index.pt" \
      --reference-decoded "$output/$precision-decoder-fp16-p$index/decoded.pt" \
      --candidate-decoded "$output/$precision-decoder-fp4-p$index/decoded.pt" \
      --output "$output/decoder-$precision-p$index.json"
  done
done
for index in "${quality_indices[@]}"; do
  [[ -f "$output/bf16/sample-$index.pt" && -f "$output/fp4/sample-$index.pt" ]] || continue
  python examples/h3/compare_outputs.py \
    --reference-latents "$output/bf16/sample-$index.pt" \
    --candidate-latents "$output/fp4/sample-$index.pt" \
    --reference-decoded "$output/bf16-decoder-fp16-p$index/decoded.pt" \
    --candidate-decoded "$output/fp4-decoder-fp16-p$index/decoded.pt" \
    --output "$output/denoiser-p$index.json"
done
