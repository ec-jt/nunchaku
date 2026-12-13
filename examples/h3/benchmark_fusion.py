"""Compare fused preparation with current H3 arithmetic and actual FP4 layers."""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import torch


def measure(call, repeats=15):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        result = call()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b))
    return dict(median_ms=statistics.median(values), samples_ms=values), result


def compare(a, b):
    delta = a.float() - b.float()
    return dict(
        equal=torch.equal(a, b),
        different=int((a != b).sum()),
        elements=a.numel(),
        max_abs=float(delta.abs().max()),
        relative_rmse=float(delta.norm() / b.float().norm().clamp_min(1e-30)),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.quant_ops
    from calibrated_runtime import read_layer
    from mlp_fusion import prepare
    from qkv_pack_fusion import pack
    from transport_kernels import pack_int8, unpack_int8

    torch.set_num_threads(1)
    torch.manual_seed(310)
    records = []

    def emit(record):
        records.append(record)
        print(json.dumps(record), flush=True)
        Path(args.output).write_text(json.dumps(records, indent=2) + "\n")

    for tokens, world, start, stop in [(73, 7, 0, 4), (5393, 7, 4, 8), (4719, 8, 4, 7)]:
        qkv = torch.randn(tokens, 3, 56, 128, device="cuda", dtype=torch.bfloat16)
        pairs = 64 if tokens == 73 else 48
        angle = torch.randn(tokens, pairs, device="cuda", dtype=torch.float32)
        rope = (
            torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], -1)
            .to(qkv.dtype)
            .reshape(1, tokens, 1, pairs, 2, 2)
        )
        qw, kw = [torch.randn(128, device="cuda", dtype=qkv.dtype) for _ in range(2)]

        def baseline():
            value = qkv.clone()
            comfy.quant_ops.ck.rms_rope_split_half_(
                value[:, 0].unsqueeze(0), value[:, 1].unsqueeze(0), rope, qw, kw, epsilon=1e-5, rot_dim=pairs * 2
            )
            send = value.reshape(tokens, 3, world, 56 // world, 128).permute(2, 0, 1, 3, 4)
            return pack_int8(send[:, :, :, start:stop])

        control_time, control = measure(baseline)
        fused_time, fused = measure(lambda: pack(qkv, rope, qw, kw, world, start, stop, 1e-5))
        shape = (world, tokens, 3, stop - start, 128)
        emit(
            dict(
                kind="qkv_pack",
                tokens=tokens,
                world=world,
                heads=[start, stop],
                control=control_time,
                fused=fused_time,
                packet_equal=torch.equal(control, fused),
                output=compare(unpack_int8(fused, shape, qkv.dtype), unpack_int8(control, shape, qkv.dtype)),
            )
        )
    qkv = rope = None
    os.environ["H3_STABLE_LOWRANK"] = "1"
    directory = root / "models/h3-pdd-full-svdq-r32"
    manifest = json.loads((directory / "manifest.json").read_text())
    for block in [0, 36]:
        name = f"blocks.{block}.mlp.fc2"
        layer = read_layer(directory, name, manifest["layers"][name]).cuda()
        for rows in [257, 5393]:
            gate_up = torch.randn(rows, 2 * layer.in_features, device="cuda", dtype=torch.bfloat16)

            def baseline_mlp():
                gate, up = gate_up.chunk(2, -1)
                return layer.quantize(torch.nn.functional.silu(gate).mul_(up))

            control_time, control = measure(baseline_mlp)
            fused_time, fused = measure(lambda: prepare(gate_up, layer))
            output = torch.empty(rows, layer.out_features, device="cuda", dtype=gate_up.dtype)
            reference = layer.forward_quant(*control, output=output).clone()
            candidate = layer.forward_quant(*fused, output=output).clone()
            repeat = prepare(gate_up, layer)
            emit(
                dict(
                    kind="swiglu_prepare",
                    block=block,
                    rows=rows,
                    control=control_time,
                    fused=fused_time,
                    packed_equal=torch.equal(control[0], fused[0]),
                    scale_equal=torch.equal(control[1].view(torch.uint8), fused[1].view(torch.uint8)),
                    lowrank=compare(fused[2], control[2]),
                    output=compare(candidate, reference),
                    repeatable=all(
                        torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(fused, repeat)
                    ),
                )
            )


if __name__ == "__main__":
    main()
