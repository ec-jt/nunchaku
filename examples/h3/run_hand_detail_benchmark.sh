#!/usr/bin/env bash
set -euo pipefail
root="${H3_RUN_ROOT:-/mnt/nvme0/h3-svdquant-20261211}"
study="$root/artifacts/hand-detail"
exec 9>"$root/work/h3-gpu-phase.lock"
flock 9
test -f "$study/training-complete"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
cd "$root/nunchaku"
select_export() {
  "$root/.venv/bin/python" - "$study/training-$1" <<'PY'
import json,pathlib,sys
p=pathlib.Path(sys.argv[1]); s=json.loads((p/"selection.json").read_text())
candidate=p/f"export-{s['best_trained_iteration']}"
assert (candidate/"manifest.json").is_file()
(p/"selected-trained.json").write_text(json.dumps(dict(path=str(candidate),validation_mean=s["best_trained"]),indent=2)+"\n")
print(candidate)
PY
}
latent=$(select_export latent)
decoded=$(select_export decoded)
export H3_SMD_ROOT="$root/models/smd8-t2va"
export H3_EXACT_ADALN_PATH="$root/models/h3-exact-adaln-smd8-v2" H3_ARITHMETIC_MODE=both
export H3_CONDITIONING="$root/artifacts/bf16-quality/original-conditioning.pt"
export H3_ATTENTION=vc H3_REPEATS=3 H3_INDICES=3,4,1,2 H3_SAVE_MEDIA=1
export H3_QKV_FUSION=off H3_HEAD_CHUNK=4 H3_PIPELINE_SCHEDULE=grouped
export H3_ATTENTION_PIPELINE=overlap H3_OVERLAP_COPY=peer_enabled
export H3_MLP_FUSION=native H3_RETURN_FUSION=1
export H3_QKV_PACKET_PRECISION=int8 H3_RETURN_PACKET_PRECISION=int8
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,pcie.link.gen.current,pcie.link.width.current \
  --format=csv -l 1 > "$study/pcie-during-benchmark.csv" &
pcie_pid=$!
trap 'kill "$pcie_pid" 2>/dev/null || true; wait "$pcie_pid" 2>/dev/null || true' EXIT
run_arm() {
  export H3_SVDQ_DIT="$2" H3_SEED_BASE="$3"
  bash examples/h3/run_nunchux_fast.sh "$study/$1" > "$study/$1.log" 2>&1
}
run_arm control-opening "$root/models/h3-smd-native-best-r32" 1000
run_arm hand-latent "$latent" 1000
run_arm hand-decoded "$decoded" 1000
run_arm hand-latent-secondary "$latent" 2000
run_arm hand-decoded-secondary "$decoded" 2000
run_arm control-closing "$root/models/h3-smd-native-best-r32" 1000
# Untimed visual diagnostics on the held-out candidate scenes, after all timings.
export H3_CONDITIONING="$study/conditioning.pt" H3_REPEATS=1 H3_INDICES=8,9,10,11
run_arm validation-control "$root/models/h3-smd-native-best-r32" 6100
run_arm validation-latent "$latent" 6100
run_arm validation-decoded "$decoded" 6100
touch "$study/benchmark-complete"
