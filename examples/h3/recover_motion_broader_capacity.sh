#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
grep -q 'OutOfMemoryError' "$study/broader-bf16-outputs.log"
test ! -e "$study/broader-bf16-outputs-failed-cache1"
mv "$study/broader-bf16-outputs" "$study/broader-bf16-outputs-failed-cache1"
mv "$study/broader-bf16-outputs.log" "$study/broader-bf16-outputs-failed-cache1.log"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three H3_STABLE_LOWRANK=1 H3_MLP_FUSION=off
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
pids=()
for pair in a b; do
 devices=0,1; indices=0,1; list="0 1"
 if [[ "$pair" == b ]]; then devices=2,3; indices=2,3; list="2 3"; fi
 (
  export CUDA_VISIBLE_DEVICES="$devices"
  python examples/h3/motion_capacity_control.py --root "$root" --precision fp4 --indices "$indices" \
   --conditioning "$root/artifacts/fusion-acceptance/broader-conditioning.pt" \
   --projection-dir "$root/models/h3-pdd-bf16-output-controls-cpu" --families attn.out_proj,mlp.fc2 \
   --output "$study/broader-bf16-capacity-$pair/latents" > "$study/broader-bf16-capacity-$pair.log" 2>&1
  for index in $list; do
   python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$study/broader-bf16-capacity-$pair/latents/sample-$index.pt" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --output "$study/broader-bf16-capacity-$pair/decoded-$index" > "$study/broader-bf16-capacity-decode-$index.log" 2>&1
  done
 ) &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" == 0 ]]
touch "$study/broader-controls-complete"
