#!/usr/bin/env bash
# Time a selected trained candidate even if its validation fails to beat baseline.
# Promotion additionally requires held-out motion/audio review.
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/smd-qat"
training="${H3_RECOVERY_TRAINING:-$study/training-int8}"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$training/complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
candidate=$("$root/.venv/bin/python" - "$training" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
exports = [(json.loads(p.read_text())["recovery"]["validation_mean"], p.parent)
           for p in root.glob("export-*/manifest.json")]
assert exports
score, selected = min(exports)
(root / "selected-trained.json").write_text(json.dumps({"path": str(selected), "validation_mean": score}, indent=2)+"\n")
print(selected)
PY
)
export H3_SMD_ROOT="$root/models/smd8-t2va"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2" H3_ARITHMETIC_MODE=both
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_ATTENTION=vc H3_REPEATS=3 H3_INDICES=3,4,1,2 H3_SAVE_MEDIA=1
export H3_QKV_FUSION=off H3_HEAD_CHUNK=4 H3_PIPELINE_SCHEDULE=grouped
export H3_ATTENTION_PIPELINE=overlap H3_OVERLAP_COPY=peer_enabled
export H3_MLP_FUSION=native H3_RETURN_FUSION=1
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
  --format=csv -l 1 > "$study/pcie-during-recovery.csv" &
pcie_pid=$!
trap 'kill "$pcie_pid" 2>/dev/null || true; wait "$pcie_pid" 2>/dev/null || true' EXIT
run_arm() {
  export H3_SVDQ_DIT="$2" H3_SEED_BASE="$3"
  bash examples/h3/run_nunchux_fast.sh "$study/$1" > "$study/$1.log" 2>&1
}
run_arm recovery-control-opening "$root/models/h3-smd-native-best-r32" 1000
run_arm recovery-candidate "$candidate" 1000
run_arm recovery-candidate-secondary "$candidate" 2000
run_arm recovery-control-closing "$root/models/h3-smd-native-best-r32" 1000
touch "$study/recovery-benchmark-complete"
