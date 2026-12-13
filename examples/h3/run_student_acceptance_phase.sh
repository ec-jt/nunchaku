#!/usr/bin/env bash
# Separate untimed model/attention/decoder/reference quality acceptance.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/student-quality"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/smd-calibration-complete"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three
trap 'for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || true; done' EXIT
CUDA_VISIBLE_DEVICES=0,1,2,3 python examples/h3/student_port_controls.py \
  --root "$root" --output "$study/smd-port-fp4" --precision fp4 --attention vc \
  --svdq-dir "$root/models/h3-smd-native-best-r32" \
  --exact-adaln-path "$root/models/h3-exact-adaln-smd8-v2" > "$study/smd-port-fp4.log" 2>&1 &
fp4_pid=$!
CUDA_VISIBLE_DEVICES=4,5,6,7 python examples/h3/student_quality_control.py \
  --model "$root/models/native-diffusers" --arm smd8 --task ref2va \
  --adapter-root "$root/models/smd8-ref2va" --fixed-seed 821 --indices 1,2 --devices 4 \
  --conditioning "$root/artifacts/fusion-acceptance/reference-fixtures" \
  --output "$study/smd8-ref2va/latents" > "$study/smd8-ref2va.log" 2>&1 &
ref_pid=$!
wait "$fp4_pid"
wait "$ref_pid"
# The separate VDN model keeps its released eight-step Ref2VA-like route.
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$root/.venv-vdn/bin/python" examples/h3/benchmark_reference_routes.py \
  --root "$root" --fixtures "$root/artifacts/fusion-acceptance/reference-fixtures" \
  --route vdn --vdn-fp32-statistics --output "$study/vdn-ref2va-like" > "$study/vdn-ref2va-like.log" 2>&1
decode_jobs=()
slot=0
decode_one() {
  local sample="$1" output="$2"
  test ! -e "$output"
  CUDA_VISIBLE_DEVICES="$slot" python examples/h3/decode.py --comfy "$root/ComfyUI" \
    --sample "$sample" --output "$output" \
    --video-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae /mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors \
    > "$output.log" 2>&1 &
  decode_jobs+=("$!")
  slot=$((slot+1))
  if (( slot == 8 )); then
    for pid in "${decode_jobs[@]}"; do wait "$pid"; done
    decode_jobs=(); slot=0
  fi
}
for precision in bf16 fp4; do
  backends=(vc); if [[ "$precision" == bf16 ]]; then backends=(bf16 vc); fi
  for backend in "${backends[@]}"; do
    folder="$study/smd-port-$precision/$backend"
    for index in 1 2 3 4; do
      decode_one "$folder/latents/sample-$index.pt" "$folder/decoded-$index"
    done
  done
done
for index in 1 2; do
  decode_one "$study/smd8-ref2va/latents/sample-$index.pt" "$study/smd8-ref2va/decoded-$index"
done
if [[ -f "$study/serving-complete" ]]; then
  for index in 1 2 3 4; do
    decode_one "$study/serving-smd/sample-$index-r0.pt" "$study/serving-smd-fp16-decoder-$index"
  done
fi
for pid in "${decode_jobs[@]}"; do wait "$pid"; done
touch "$study/acceptance-renders-complete"
