"""Compare the full native H3 SwiGLU boundary with unchanged calibrated FP4."""

import argparse
import copy
import json
import os
from pathlib import Path

import torch
from benchmark_fusion import compare, measure
from calibrated_runtime import read_layer
from native_mlp_fusion import interleave, prepare


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--svdq-dir", help="Explicit calibrated denoiser overlay")
    p.add_argument("--memory-check", action="store_true", help="One native call per shape, without timing loops")
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    os.environ["H3_STABLE_LOWRANK"] = "1"
    torch.set_num_threads(4)
    torch.manual_seed(491)
    directory = Path(args.svdq_dir) if args.svdq_dir else Path(args.root) / "models/h3-pdd-full-svdq-r32"
    manifest = json.loads((directory / "manifest.json").read_text())
    records = []
    for block in ((0,) if args.memory_check else (0, 36)):
        fc1, fc2 = [
            read_layer(directory, f"blocks.{block}.mlp.{name}", manifest["layers"][f"blocks.{block}.mlp.{name}"]).cuda()
            for name in ("fc1", "fc2")
        ]
        candidate = copy.deepcopy(fc1)
        interleave(candidate)
        for m in (73, 5393):
            x = torch.randn(m, fc1.in_features, device="cuda", dtype=torch.bfloat16)
            if args.memory_check:
                result = prepare(candidate, fc2, x)
                torch.cuda.synchronize()
                row = dict(block=block, rows=m, memory_check_completed=True)
                records.append(row)
                print(json.dumps(row), flush=True)
                (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
                del result
                continue

            def baseline():
                gate, up = fc1(x).chunk(2, -1)
                activated = torch.nn.functional.silu(gate).mul_(up)
                return (*fc2.quantize(activated), activated)

            base_time, base = measure(baseline, repeats=7)
            native_time, native = measure(lambda: prepare(candidate, fc2, x), repeats=7)
            y = torch.empty(m, fc2.out_features, device=x.device, dtype=x.dtype)
            expected = fc2.forward_quant(*base[:3], output=y).clone()
            actual = fc2.forward_quant(*native[:3], output=y).clone()
            again = prepare(candidate, fc2, x)
            row = dict(
                block=block,
                rows=m,
                control=base_time,
                native=native_time,
                activation=compare(native[3], base[3]),
                lowrank=compare(native[2], base[2]),
                scales_equal=torch.equal(native[1].view(torch.uint8), base[1].view(torch.uint8)),
                output=compare(actual, expected),
                repeatable=all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(native, again)),
            )
            records.append(row)
            print(json.dumps(row), flush=True)
            (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
