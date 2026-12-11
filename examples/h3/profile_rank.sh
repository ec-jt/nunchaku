#!/usr/bin/env bash
# Invoke through torchrun --no-python bash profile_rank.sh profile_layout.py ...
set -euo pipefail
if [[ ${LOCAL_RANK:-0} == 0 ]]; then
  mkdir -p "${H3_PROFILE_OUTPUT:?Set a fresh trace output directory}"
  exec nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --discard-environment=true --capture-range=cudaProfilerApi --capture-range-end=stop \
    --output="$H3_PROFILE_OUTPUT/dit-rank0" python "$@"
else
  exec python "$@"
fi
