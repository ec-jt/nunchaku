#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/motion-ghosting"
cd "$root/nunchaku"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
export PATH="$root/.venv/bin:$PATH" PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1
python -m torch.distributed.run --standalone --nproc-per-node=2 examples/h3/check_transport_precision.py \
 --output "$study/packet-cache-distributed.json" > "$study/packet-cache-distributed.log" 2>&1
grep -q 'OutOfMemoryError' "$study/broader-bf16-outputs.log"
test ! -e "$study/broader-bf16-outputs-failed-cap85"
mv "$study/broader-bf16-outputs" "$study/broader-bf16-outputs-failed-cap85"
mv "$study/broader-bf16-outputs.log" "$study/broader-bf16-outputs-failed-cap85.log"
export H3_SVDQ_DIT="$root/models/h3-pdd-native-best-r32"
export H3_CONDITIONING="$root/artifacts/fusion-acceptance/broader-conditioning.pt"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-pdd8"
export H3_ARITHMETIC_MODE=port H3_ATTENTION=vc H3_REPEATS=2 H3_INDICES=0,1,2,3 H3_SAVE_MEDIA=1
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8 H3_QKV_FUSION=off
export H3_CUDA_MEMORY_FRACTION=0.85 H3_HEAD_PIPELINE_CACHE_SIZE=1
export H3_BF16_PROJECTIONS_DIR="$root/models/h3-pdd-bf16-output-controls-cpu"
export H3_BF16_PROJECTION_FAMILIES=attn.out_proj,mlp.fc2 H3_PROJECTION_DTYPE=bf16
bash examples/h3/run_nunchux_fast.sh "$study/broader-bf16-outputs" > "$study/broader-bf16-outputs.log" 2>&1
touch "$study/broader-controls-complete"
