#!/usr/bin/env bash
# Reference routes retain their own eight-step students; never load the T2VA export.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
if [[ ! -f "$study/final32-benchmark-complete" ]]; then
  bash "$root/nunchaku/examples/h3/run_smd_recovery_final_checkpoint.sh"
fi
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/recovery-benchmark-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=0,1,2,3 "$root/.venv/bin/python" examples/h3/student_quality_control.py \
  --model "$root/models/native-diffusers" --arm smd8 --task ref2va \
  --adapter-root "$root/models/smd8-ref2va" --fixed-seed 821 --indices 1,2 --devices 4 \
  --conditioning "$root/artifacts/fusion-acceptance/reference-fixtures" \
  --output "$study/smd8-ref2va/latents" > "$study/smd8-ref2va.log" 2>&1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$root/.venv-vdn/bin/python" examples/h3/benchmark_reference_routes.py \
  --root "$root" --fixtures "$root/artifacts/fusion-acceptance/reference-fixtures" \
  --route vdn --vdn-fp32-statistics --output "$study/vdn-ref2va-like" > "$study/vdn-ref2va-like.log" 2>&1
for index in 1 2; do
  CUDA_VISIBLE_DEVICES=0 "$root/.venv/bin/python" examples/h3/decode.py \
    --comfy "$root/ComfyUI" --sample "$study/smd8-ref2va/latents/sample-$index.pt" \
    --output "$study/smd8-ref2va/decoded-$index" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    > "$study/smd8-ref2va/decode-$index.log" 2>&1
done
touch "$study/references-complete"
