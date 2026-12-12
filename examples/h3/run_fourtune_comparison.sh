#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
arm="${1:?baseline, student, or control}"
output="${2:?new output directory}"
layout="${3:-sp8}"
attention="${4:-sol}"
mode="${5:-denoise}"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1
case "$mode" in
  denoise) entrypoint=benchmark_layout.py ;;
  pipeline)
    entrypoint=benchmark_pipeline.py
    export H3_TEXT_ENCODER=/mnt/nvme2/comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
    export H3_VIDEO_VAE=/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors
    export H3_AUDIO_VAE=/mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors
    export H3_SVDQ_DECODER="$root/models/h3-decoder-full-svdq-r32"
    ;;
  *) exit 2 ;;
esac
case "$layout" in
  sp1) world=1; export CUDA_VISIBLE_DEVICES=0 ;;
  sp2) world=2; export CUDA_VISIBLE_DEVICES=0,1 ;;
  sp8) world=8; export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
  *) exit 2 ;;
esac
case "$arm" in
  baseline) overlay=h3-pdd-full-svdq-r32; steps=8; sparse_steps=6 ;;
  student) overlay=h3-fourtune-pilot-4step; steps=4; sparse_steps=2 ;;
  control) overlay=h3-fourtune-untrained-4step; steps=4; sparse_steps=2 ;;
  *) exit 2 ;;
esac
test ! -e "$output"
python -m torch.distributed.run --standalone --nproc-per-node="$world" \
  "examples/h3/$entrypoint" --layout "$layout" --comfy "$root/ComfyUI" \
  --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  --quant-dir "$root/models/h3-svdq-fp4-r32" --svdq-dir "$root/models/$overlay" \
  --keep-bf16-blocks '' --conditioning "$root/artifacts/conditioning.pt" \
  --pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors" \
  --pdd-time-embedder "$root/models/pdd/time_embedder.safetensors" \
  --attention "$attention" --sol-end-step "$sparse_steps" --transport int8_packed \
  --steps "$steps" --width 1344 --height 768 --frames 124 \
  --warmup-steps "$steps" --repeats 3 --indices 3,4 --output "$output"
