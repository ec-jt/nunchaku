#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
arm="${1:?Specify baseline or calibrated}"
output="${2:?Specify a new output directory}"
cd "$root"
export PATH="$root/.venv/bin:$PATH"
export PYTHONPATH="$root/nunchaku" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export H3_FP6_CUTLASS="$root/work/SageAttention/sageattention3_blackwell/csrc/cutlass"
export H3_TEXT_ENCODER=/mnt/nvme2/comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
export H3_VIDEO_VAE=/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors
export H3_AUDIO_VAE=/mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1
unset H3_SVDQ_DECODER
case "$arm" in
  baseline)
    extra=(--fp6-dir "$root/models/h3-w6a6-pdd-r0" --fp6-blocks 1,31,32,33,34,35,36,37 --fp6-variant 1)
    ;;
  calibrated)
    extra=(--svdq-dir "$root/models/h3-pdd-full-svdq-r32")
    export H3_SVDQ_DECODER="$root/models/h3-decoder-full-svdq-r32"
    ;;
  *) exit 2 ;;
esac
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  "$root/nunchaku/examples/h3/benchmark_pipeline.py" --layout sp8 --comfy "$root/ComfyUI" \
  --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  --quant-dir "$root/models/h3-svdq-fp4-r32" --conditioning "$root/artifacts/conditioning.pt" \
  --pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --pdd-time-embedder "$root/models/pdd/time_embedder.safetensors" \
  "${extra[@]}" --attention sol --transport int8_packed --steps 8 \
  --width 1344 --height 768 --frames 124 --warmup-steps 8 --repeats 3 --indices 3,4 --output "$output"
