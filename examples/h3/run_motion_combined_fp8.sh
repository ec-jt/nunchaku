#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
while [[ ! -f "$study/audits-complete" ]]; do sleep 5; done
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_ARITHMETIC_MODE=port H3_ATTENTION=vc H3_SAVE_MEDIA=1
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8 H3_QKV_FUSION=off H3_CUDA_MEMORY_FRACTION=0.9
export H3_BF16_PROJECTIONS_DIR="$root/models/h3-pdd-bf16-sensitive-controls"
export H3_BF16_PROJECTION_FAMILIES=attn.qkv_proj,attn.out_proj,mlp.fc2 H3_PROJECTION_DTYPE=fp8
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt" H3_REPEATS=3 H3_INDICES=3,4
bash examples/h3/run_nunchux_fast.sh "$study/fp8-sensitive" > "$study/fp8-sensitive.log" 2>&1
export H3_CONDITIONING="$root/artifacts/fusion-acceptance/broader-conditioning.pt" H3_REPEATS=2 H3_INDICES=0,1,2,3
bash examples/h3/run_nunchux_fast.sh "$study/broader-fp8-sensitive" > "$study/broader-fp8-sensitive.log" 2>&1
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. CUDA_VISIBLE_DEVICES=0
python examples/h3/audit_motion_serving.py --root "$root" --arms fp8-sensitive \
 --output "$study/combined-audit.json" > "$study/combined-audit.log" 2>&1
python examples/h3/audit_motion_serving.py --root "$root" --arms broader-fp8-sensitive --indices 0,1,2,3 --repeats 2 \
 --conditioning "$H3_CONDITIONING" --output "$study/combined-broader-audit.json" > "$study/combined-broader-audit.log" 2>&1
for index in 3 4; do
 position=$(( (index-3)*3 ))
 python examples/h3/compare_outputs.py \
  --reference-latents "$study/capacity-bf16/latents/sample-$index.pt" \
  --reference-decoded "$study/capacity-bf16/decoded-$index/decoded.pt" \
  --candidate-latents "$study/fp8-sensitive/sample-$index-r0.pt" \
  --candidate-decoded "$study/fp8-sensitive/decoded-$position.pt" \
  --output "$study/similarity/fp8-sensitive-$index.json" >> "$study/combined-similarity.log" 2>&1
done
export HF_HUB_OFFLINE=1
python examples/h3/audit_media_acceptance.py --asr --cache "$root/work/hf-cache/hub" \
 --videos "$study/fp8-sensitive/pipeline-3.mp4" "$study/broader-fp8-sensitive/pipeline-2.mp4" \
 --output "$study/combined-media-audit.json" > "$study/combined-media-audit.log" 2>&1
touch "$study/combined-controls-complete"
