#!/usr/bin/env bash
# Eight-step calibrated PDD. Keep 480p and 768p results in separate directories.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
layout="${1:?sp1, sp2, sp4, sp7, or sp8}"
resolution="${2:?480 or 768}"
mode="${3:?denoise, pipeline, resident, resident-single, profile, or post-profile}"
output="${4:?new output directory}"
cd "$root/nunchaku"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_P2P_LEVEL=SYS NCCL_P2P_READ_ENABLE=1 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1
export H3_TEXT_ENCODER=/mnt/nvme2/comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
export H3_VIDEO_VAE=/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors
export H3_AUDIO_VAE=/mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors
export H3_SVDQ_DECODER="$root/models/h3-decoder-full-svdq-r32"
case "$layout" in
  sp1) world=1; export CUDA_VISIBLE_DEVICES=0 ;;
  sp2) world=2; export CUDA_VISIBLE_DEVICES=0,1 ;;
  sp4) world=4; export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
  sp7) world=7; export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 ;;
  sp8) world=8; export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
  *) exit 2 ;;
esac
case "$resolution" in
  480) width=832; height=480 ;;
  768) width=1344; height=768 ;;
  *) exit 2 ;;
esac
launcher=(python -m torch.distributed.run --standalone --nproc-per-node="$world")
repeats="${H3_REPEATS:-3}"
indices="${H3_INDICES:-3,4}"
case "$mode" in
  denoise) entrypoint=benchmark_layout.py ;;
  pipeline) entrypoint=benchmark_pipeline.py ;;
  resident)
    test "$world" -lt 8
    entrypoint=benchmark_resident_pipeline.py
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 H3_AUX_DEVICE="$world"
    ;;
  post-profile)
    test "$world" -lt 8
    entrypoint=benchmark_resident_pipeline.py
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 H3_AUX_DEVICE="$world"
    export H3_PROFILE_POSTDECODE=1 H3_PROFILE_OUTPUT="$output/trace"
    launcher+=(--no-python bash examples/h3/profile_post_rank.sh)
    repeats=2; indices=3
    ;;
  resident-single)
    test "$world" -eq 1
    entrypoint=benchmark_resident_pipeline.py
    export CUDA_VISIBLE_DEVICES=0 H3_AUX_DEVICE=0 H3_SHARED_AUX=1
    ;;
  profile)
    entrypoint=profile_layout.py
    export H3_PROFILE_OUTPUT="$output/trace"
    launcher+=(--no-python bash examples/h3/profile_rank.sh)
    repeats=2; indices=3
    ;;
  *) exit 2 ;;
esac
test ! -e "$output"
if [[ -n "${H3_GEOMETRY_PAIRS:-}" ]]; then
  [[ "$layout" == sp7 && "$mode" == denoise ]] || exit 2
  entrypoint=geometry_pairs.py
fi
if [[ -n "${H3_GEOMETRY_CAPTURE:-}${H3_GEOMETRY_WEIGHTS:-}" ]]; then
  [[ "$layout" == sp7 && "$mode" == resident ]] || exit 2
  [[ -z "${H3_MOTION_CAPTURE:-}${H3_MOTION_FACTORS:-}" ]] || exit 2
  entrypoint=geometry_resident.py
fi
if [[ -n "${H3_MOTION_CAPTURE:-}${H3_MOTION_FACTORS:-}" ]]; then
  test "$layout" = sp7 && test "$mode" = resident || exit 2
  entrypoint=motion_resident.py
fi
if [[ -n "${H3_POLICY_ROLLOUT:-}${H3_POLICY_WEIGHTS:-}" ]]; then
  [[ "$layout" == sp7 && "$resolution" == 768 && -n "${H3_SMD_ROOT:-}" ]] || exit 2
  if [[ -n "${H3_POLICY_ROLLOUT:-}" ]]; then
    [[ "$entrypoint" == benchmark_layout.py ]] || exit 2
  else
    [[ "$mode" == resident && "$entrypoint" == benchmark_resident_pipeline.py ]] || exit 2
  fi
  entrypoint=policy_resident.py
fi
if [[ -n "${H3_ROLLOUT_TRAIN:-}${H3_ROLLOUT_HEAD:-}" ]]; then
  [[ "$layout" == sp7 && "$resolution" == 768 && -n "${H3_SMD_ROOT:-}" ]] || exit 2
  if [[ -n "${H3_ROLLOUT_TRAIN:-}" ]]; then
    [[ "$entrypoint" == benchmark_layout.py && -z "${H3_ROLLOUT_HEAD:-}" ]] || exit 2
  else
    [[ "$mode" == resident && "$entrypoint" == benchmark_resident_pipeline.py ]] || exit 2
  fi
  entrypoint=rollout_resident.py
fi
if [[ -n "${H3_STEP5_PRECISION:-}" ]]; then
  [[ "$layout" == sp7 && "$resolution" == 768 && -n "${H3_SMD_ROOT:-}" && "$entrypoint" == benchmark_layout.py ]] || exit 2
  entrypoint=step5_precision.py
fi
if [[ -n "${H3_STE_STUDY:-}" ]]; then
  [[ "$layout" == sp7 && "$resolution" == 768 && -n "${H3_SMD_ROOT:-}" ]] || exit 2
  [[ "$entrypoint" == benchmark_layout.py || ( "$mode" == resident && "$entrypoint" == benchmark_resident_pipeline.py ) ]] || exit 2
  entrypoint=ste_resident.py
fi
extra=()
student=()
if [[ -n "${H3_SMD_ROOT:-}" ]]; then
  student+=(--smd-root "$H3_SMD_ROOT")
else
  student+=(--pdd-adapter "$root/models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors")
  student+=(--pdd-time-embedder "$root/models/pdd/time_embedder.safetensors")
fi
extra+=(--arithmetic-mode "${H3_ARITHMETIC_MODE:-port}" --arithmetic-implementation "${H3_ARITHMETIC_IMPLEMENTATION:-fused}")
if [[ -n "${H3_EXACT_ADALN_PATH:-}" ]]; then
  extra+=(--exact-adaln-path "$H3_EXACT_ADALN_PATH")
fi
if [[ -n "${H3_BF16_PROJECTIONS_DIR:-}" ]]; then
  extra+=(--bf16-projections-dir "$H3_BF16_PROJECTIONS_DIR" --bf16-projection-families "${H3_BF16_PROJECTION_FAMILIES:-attn.out_proj}")
  extra+=(--cuda-memory-fraction "${H3_CUDA_MEMORY_FRACTION:-0.9}")
  extra+=(--projection-dtype "${H3_PROJECTION_DTYPE:-bf16}")
elif [[ -n "${H3_CUDA_MEMORY_FRACTION:-}" ]]; then
  extra+=(--cuda-memory-fraction "$H3_CUDA_MEMORY_FRACTION")
fi
"${launcher[@]}" "examples/h3/$entrypoint" --layout "$layout" --comfy "$root/ComfyUI" \
  --checkpoint "$root/models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  --quant-dir "$root/models/h3-svdq-fp4-r32" --svdq-dir "${H3_SVDQ_DIT:-$root/models/h3-pdd-full-svdq-r32}" \
  --keep-bf16-blocks '' --conditioning "${H3_CONDITIONING:-$root/artifacts/conditioning.pt}" \
  "${student[@]}" \
  --attention "${H3_ATTENTION:-sol}" --sol-end-step 6 --transport "${H3_TRANSPORT:-int8_packed}" \
  --steps 8 --width "$width" --height "$height" --frames "${H3_FRAMES:-124}" \
  --warmup-steps 8 --repeats "$repeats" --indices "$indices" --seed-base "${H3_SEED_BASE:-1000}" "${extra[@]}" --output "$output"
