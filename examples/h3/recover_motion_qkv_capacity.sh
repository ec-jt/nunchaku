#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
grep -q 'out of memory' "$study/bf16-qkv.log"
test -f "$root/models/h3-pdd-bf16-attention-controls/manifest.json"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three H3_STABLE_LOWRANK=1 H3_MLP_FUSION=off
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
pids=()
for arm in qkv attention; do
 devices=0,1; families=attn.qkv_proj
 if [[ "$arm" == attention ]]; then devices=2,3; families=attn.qkv_proj,attn.out_proj; fi
 (
  export CUDA_VISIBLE_DEVICES="$devices"
  python examples/h3/motion_capacity_control.py --root "$root" --precision fp4 \
   --projection-dir "$root/models/h3-pdd-bf16-attention-controls" --families "$families" \
   --output "$study/capacity-bf16-$arm/latents" > "$study/capacity-bf16-$arm.log" 2>&1
  for index in 3 4; do
   python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$study/capacity-bf16-$arm/latents/sample-$index.pt" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --output "$study/capacity-bf16-$arm/decoded-$index" > "$study/capacity-bf16-$arm-decode-$index.log" 2>&1
  done
 ) &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" == 0 ]]
touch "$study/qkv-controls-complete"
