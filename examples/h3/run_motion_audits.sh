#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
while [[ ! -f "$study/broader-controls-complete" ]]; do sleep 5; done
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. CUDA_VISIBLE_DEVICES=0
python examples/h3/audit_motion_serving.py --root "$root" \
 --arms control-opening,packets-bf16,bf16-attn-output,bf16-mlp-output,bf16-both-outputs,fp8-both-outputs,fp8-qkv,control-closing \
 --output "$study/serving-audit.json" > "$study/serving-audit.log" 2>&1
python examples/h3/audit_motion_serving.py --root "$root" \
 --arms broader-current,broader-fp8-outputs,broader-bf16-outputs --indices 0,1,2,3 --repeats 2 \
 --conditioning "$root/artifacts/fusion-acceptance/broader-conditioning.pt" \
 --output "$study/broader-audit.json" > "$study/broader-audit.log" 2>&1
mkdir "$study/similarity"
for index in 3 4; do
 position=$(( (index-3)*3 ))
 for arm in control-opening packets-bf16 bf16-attn-output bf16-mlp-output bf16-both-outputs fp8-both-outputs fp8-qkv; do
  python examples/h3/compare_outputs.py \
   --reference-latents "$study/capacity-bf16/latents/sample-$index.pt" \
   --reference-decoded "$study/capacity-bf16/decoded-$index/decoded.pt" \
   --candidate-latents "$study/$arm/sample-$index-r0.pt" \
   --candidate-decoded "$study/$arm/decoded-$position.pt" \
   --output "$study/similarity/$arm-$index.json" >> "$study/similarity.log" 2>&1
 done
done
export HF_HUB_OFFLINE=1
python examples/h3/audit_media_acceptance.py --asr --cache "$root/work/hf-cache/hub" \
 --videos "$study/control-opening/pipeline-3.mp4" "$study/fp8-both-outputs/pipeline-3.mp4" \
 "$study/bf16-both-outputs/pipeline-3.mp4" "$study/fp8-qkv/pipeline-3.mp4" \
 "$study/broader-current/pipeline-2.mp4" "$study/broader-fp8-outputs/pipeline-2.mp4" "$study/broader-bf16-outputs/pipeline-2.mp4" \
 --output "$study/media-audit.json" > "$study/media-audit.log" 2>&1
touch "$study/audits-complete"
