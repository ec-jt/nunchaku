#!/usr/bin/env bash
# Exclusive untimed quality/calibration phase after native controls finish.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/student-quality"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
trap 'for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || true; done' EXIT
test -f "$study/students-decoded"
python examples/h3/audit_student_controls.py --root "$root" --output "$study/control-audit.json"
decode_jobs=()
for index in 1 2 3 4; do
  half=a; if (( index > 2 )); then half=b; fi
  folder="$study/native50-seed2-$half"
  test ! -e "$folder/decoded-$index"
  CUDA_VISIBLE_DEVICES="$((index-1))" python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$folder/latents/sample-$index.pt" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --output "$folder/decoded-$index" > "$folder/decoded-$index.log" 2>&1 &
  decode_jobs+=("$!")
done
for pid in "${decode_jobs[@]}"; do wait "$pid"; done
touch "$study/native50-seed2-decoded"
CUDA_VISIBLE_DEVICES=0,1,2,3 python examples/h3/student_port_controls.py \
  --root "$root" --output "$study/smd-port-bf16" \
  --exact-adaln-path "$root/models/h3-exact-adaln-smd8-v2" \
  > "$study/smd-port-bf16.log" 2>&1 &
port_pid=$!
CUDA_VISIBLE_DEVICES=4,5,6,7 python examples/h3/capture_svdquant.py \
  --comfy "$root/ComfyUI" --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  --conditioning "$root/artifacts/conditioning.pt" --smd-root "$root/models/smd8-t2va" \
  --exact-adaln-path "$root/models/h3-exact-adaln-smd8-v2" --devices 0,1,2,3 \
  --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
  --output "$study/smd-calibration" --stage dit > "$study/smd-capture.log" 2>&1 &
capture_pid=$!
wait "$capture_pid"
args=(--comfy "$root/ComfyUI" --deepcompressor "$root/deepcompressor"
      --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors"
      --smd-root "$root/models/smd8-t2va" --smd-fused-transformer "$root/models/smd8-t2va-fused/transformer"
      --calibration "$study/smd-calibration/dit" --stage dit --activation-backend native
      --output "$root/models/h3-smd-native-svdq-r32" --rank 32)
workers=()
for gpu in 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$gpu" python examples/h3/calibrate_svdquant.py "${args[@]}" --worker "$gpu" --workers 8 \
    > "$study/smd-calibrate-$gpu.log" 2>&1 &
  workers+=("$!")
done
wait "$port_pid"
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" python examples/h3/calibrate_svdquant.py "${args[@]}" --worker "$gpu" --workers 8 \
    > "$study/smd-calibrate-$gpu.log" 2>&1 &
  workers+=("$!")
done
for pid in "${workers[@]}"; do wait "$pid"; done
python examples/h3/calibrate_svdquant.py "${args[@]}" --assemble
for recipe in up joint; do
  refit=(--source "$root/models/h3-smd-native-svdq-r32"
         --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors"
         --smd-root "$root/models/smd8-t2va" --smd-fused-transformer "$root/models/smd8-t2va-fused/transformer"
         --calibration "$study/smd-calibration/dit" --output "$root/models/h3-smd-native-$recipe-r32")
  if [[ "$recipe" == joint ]]; then refit+=(--channel-gain); fi
  workers=()
  for gpu in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="$gpu" python examples/h3/refit_svdquant.py "${refit[@]}" --worker "$gpu" --workers 8 \
      > "$study/smd-refit-$recipe-$gpu.log" 2>&1 &
    workers+=("$!")
  done
  for pid in "${workers[@]}"; do wait "$pid"; done
  python examples/h3/refit_svdquant.py "${refit[@]}" --assemble
done
python examples/h3/select_svdquant_refit.py \
  --candidates "$root/models/h3-smd-native-up-r32" "$root/models/h3-smd-native-joint-r32" \
  --output "$root/models/h3-smd-native-best-r32"
touch "$study/smd-calibration-complete"
