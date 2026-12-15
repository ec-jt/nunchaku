#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/on-policy"
j=${1:?query round}
[[ "$j" =~ ^[012]$ ]]
if ((j > 0)); then test -f "$study/capture-$j-complete"; fi
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
export PYTHONPATH="$root/nunchaku:$root/nunchaku/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
python="$root/.venv/bin/python"
mkdir -p "$study/query-$j"
run_teacher() {
    CUDA_VISIBLE_DEVICES="$1" "$python" examples/h3/policy_teacher.py --root "$root" --iteration "$j" --worker "$2" > "$study/teacher-$j-$2.log" 2>&1
}
run_teacher 0,1,2,3 0 & a=$!
run_teacher 4,5,6,7 1 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
test "$status" = 0
touch "$study/teacher-$j-complete"
