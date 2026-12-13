#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
test -f "$study/capacity-controls-complete"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three H3_STABLE_LOWRANK=1 H3_MLP_FUSION=off
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
decode() {
 python examples/h3/decode.py --comfy "$root/ComfyUI" --sample "$1" \
  --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
  --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors --output "$2"
}
(
 export CUDA_VISIBLE_DEVICES=0,1
 python examples/h3/motion_late_control.py --root "$root" --output "$study/late-control" > "$study/late-control.log" 2>&1
 for suffix in 1 2; do
  for index in 3 4; do
   decode "$study/late-control/last-$suffix-bf16/sample-$index.pt" "$study/late-control/last-$suffix-bf16/decoded-$index" \
    > "$study/late-decode-$suffix-$index.log" 2>&1
  done
 done
) &
late_pid=$!
(
 export CUDA_VISIBLE_DEVICES=2,3
 python examples/h3/motion_capacity_control.py --root "$root" --precision fp4 --svdq h3-pdd-full-svdq-r32 \
  --output "$study/capacity-original/latents" > "$study/capacity-original.log" 2>&1
 for index in 3 4; do
  decode "$study/capacity-original/latents/sample-$index.pt" "$study/capacity-original/decoded-$index" \
   > "$study/capacity-original-decode-$index.log" 2>&1
 done
) &
original_pid=$!
failed=0
wait "$late_pid" || failed=1
wait "$original_pid" || failed=1
[[ "$failed" == 0 ]]
touch "$study/late-controls-complete"
