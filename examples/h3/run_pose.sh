#!/usr/bin/env bash
# Run each stage under its own GPU lock. Inspect pose-checks.json and inspection/
# before training. The pinned label list describes this study's input clips only.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/pose-qat"
cd "$root/nunchaku"
export PYTHONPATH="$PWD:$PWD/examples/h3:$root/ComfyUI"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=12.0 HF_HUB_OFFLINE=1
export H3_STABLE_LOWRANK=1 H3_VC_BUILD="$root/work/h3-vc-sm120-v5"
export H3_VC_GROUPING=deterministic H3_VC_PREPROCESS=three H3_MLP_BUILD="$root/work/h3-fused-swiglu-v2"
export H3_REFERENCE_STUDY="$study"
python="$root/.venv/bin/python"
lock="$root/work/h3-gpu-phase.lock"
mkdir -p "$study"
case "${1:?scan, cache, train, benchmark, review or references}" in
  scan)
    PYTHONPATH="$root/work/h3-pose-deps" "$python" examples/h3/pose_scan.py "$root"
    ;;
  cache)
    flock "$lock" "$python" examples/h3/pose_cache.py "$root"
    CUDA_VISIBLE_DEVICES="" "$python" examples/h3/pose_gate.py "$root"
    ;;
  train)
    test ! -e "$study/training"
    flock "$lock" "$python" examples/h3/train_pose.py "$root"
    ;;
  benchmark)
    CUDA_VISIBLE_DEVICES="" "$python" examples/h3/audit_pose.py "$root"
    H3_MOTION_EXPERIMENT=pose bash examples/h3/run_motion_benchmark.sh
    ;;
  review)
    H3_MOTION_EXPERIMENT=pose bash examples/h3/run_motion_audit.sh serving
    ;;
  references)
    test ! -e "$study/smd8-ref2va"
    bash examples/h3/run_hand_detail_references.sh
    bash examples/h3/run_motion_audit.sh references
    ;;
  *) exit 2 ;;
esac
