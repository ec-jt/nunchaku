#!/usr/bin/env bash
set -euo pipefail
if [[ ${LOCAL_RANK:-0} == 0 ]]; then
  mkdir -p "${H3_PROFILE_OUTPUT:?Set a new trace output directory}"
  exec nsys profile --trace=cuda,cuda-sw,nvtx,nvvideo --sample=none --cpuctxsw=none \
    --discard-environment=true --capture-range=cudaProfilerApi --capture-range-end=stop \
    --output="$H3_PROFILE_OUTPUT/post-rank0" python "$@"
else
  exec python "$@"
fi
