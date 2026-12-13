#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. CUDA_VISIBLE_DEVICES=7 H3_STABLE_LOWRANK=1
mkdir -p "$study"
for index in 3 4; do
 for decoder in fp16 fp4; do
  extra=()
  if [[ "$decoder" == fp4 ]]; then extra+=(--svdq-decoder "$root/models/h3-decoder-full-svdq-r32"); fi
  python examples/h3/decode.py --comfy "$root/ComfyUI" \
   --sample "$root/artifacts/native-arithmetic/fp4-vc-port/sample-$index-r0.pt" \
   --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
   --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
   "${extra[@]}" --output "$study/fixed-latent-$decoder-p$index" > "$study/fixed-latent-$decoder-p$index.log" 2>&1
 done
done
touch "$study/decoder-controls-complete"
