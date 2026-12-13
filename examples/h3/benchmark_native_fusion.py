"""Operator acceptance for projection-to-packet, inline VC and grouped replay."""

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from benchmark_fusion import compare, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["qkv", "vc", "grouping"], required=True)
    parser.add_argument("--reference")
    parser.add_argument(
        "--memory-check", action="store_true", help="One native QKV call per shape, without timing loops"
    )
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "ComfyUI"))
    torch.set_num_threads(1)
    torch.manual_seed(471)
    records = []

    def emit(row):
        records.append(row)
        (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(row), flush=True)

    if args.mode == "qkv":
        import comfy.quant_ops
        from calibrated_runtime import read_layer
        from transport_kernels import pack_int8, unpack_int8

        sys.path.insert(0, os.environ["H3_QKV_BUILD"])
        native = importlib.import_module("h3_fused_qkv_cuda")
        os.environ["H3_STABLE_LOWRANK"] = "1"
        directory = root / "models/h3-pdd-full-svdq-r32"
        manifest = json.loads((directory / "manifest.json").read_text())
        for block in ((0,) if args.memory_check else (0, 36)):
            name = f"blocks.{block}.attn.qkv_proj"
            layer = read_layer(directory, name, manifest["layers"][name]).cuda()
            for tokens, world, chunk in [(73, 7, 4), (5393, 7, 4), (4719, 8, 4)]:
                x = torch.randn(tokens, layer.in_features, device="cuda", dtype=torch.bfloat16)
                packed, scales, low = layer.quantize(x)
                qw, kw = [torch.randn(128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
                pairs = 64 if tokens == 73 else 48
                angle = torch.randn(tokens, pairs, device="cuda")
                rope = (
                    torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], -1)
                    .to(x.dtype)
                    .reshape(1, tokens, 1, pairs, 2, 2)
                )
                local = 56 // world
                spans = [(a, min(a + chunk, local)) for a in range(0, local, chunk)]
                packets = [
                    torch.empty(
                        world, math.ceil(tokens * 3 * (b - a) * 132 / 256) * 256, device="cuda", dtype=torch.uint8
                    )
                    for a, b in spans
                ]
                raw = torch.empty(tokens, 21504, device="cuda", dtype=x.dtype)

                def baseline():
                    qkv = layer.forward_quant(packed, scales, low, raw).reshape(tokens, 3, 56, 128)
                    comfy.quant_ops.ck.rms_rope_split_half_(
                        qkv[:, 0].unsqueeze(0), qkv[:, 1].unsqueeze(0), rope, qw, kw, epsilon=1e-5, rot_dim=pairs * 2
                    )
                    send = qkv.reshape(tokens, 3, world, local, 128).permute(2, 0, 1, 3, 4)
                    return [pack_int8(send[:, :, :, a:b]) for a, b in spans]

                empty = torch.empty(0, device="cuda", dtype=x.dtype)

                def fused():
                    native.forward(
                        packed,
                        layer.qweight,
                        scales,
                        layer.wscales,
                        low,
                        layer.proj_up,
                        layer.bias if layer.bias is not None else empty,
                        layer.wcscales,
                        layer.wtscale,
                        rope,
                        qw,
                        kw,
                        packets,
                        tokens,
                        world,
                        chunk,
                        1e-5,
                    )
                    return packets

                if args.memory_check:
                    fused()
                    torch.cuda.synchronize()
                    emit(dict(block=block, tokens=tokens, world=world, memory_check_completed=True))
                    continue
                control_time, control = measure(baseline)
                fused_time, candidate = measure(fused)
                checks = []
                saved = [p.clone() for p in candidate]
                for a, b, old, new in [(a, b, old, new) for (a, b), old, new in zip(spans, control, candidate)]:
                    shape = (world, tokens, 3, b - a, 128)
                    checks.append(compare(unpack_int8(new, shape, x.dtype), unpack_int8(old, shape, x.dtype)))
                fused()
                emit(
                    dict(
                        kind="native_qkv",
                        block=block,
                        tokens=tokens,
                        world=world,
                        control=control_time,
                        fused=fused_time,
                        output=checks,
                        repeatable=all(torch.equal(a, b) for a, b in zip(saved, candidate)),
                    )
                )
        return

    data = torch.load(root / "artifacts/delta-fourtune-vc/captures/attention-p3-s0-b0.pt", weights_only=True)
    q, k, v = [data[key][:, :4].cuda().transpose(0, 1).unsqueeze(0).contiguous() for key in ["q", "k", "v"]]
    start, stop = next((a, b) for a, b, kind in data["geometry"]["segments"] if kind == "video")
    from vc_grouping import graph_permutation, video_permutation

    if args.mode == "grouping":
        control_time, control = measure(lambda: video_permutation(v, start, stop), repeats=5)
        graph_time, candidate = measure(lambda: graph_permutation(v, start, stop), repeats=5)
        before = candidate.clone()
        alternate = v.flip(2).contiguous()
        changed = graph_permutation(alternate, start, stop)
        expected = video_permutation(alternate, start, stop)
        emit(
            dict(
                kind="grouping",
                control=control_time,
                graph=graph_time,
                equal=torch.equal(control, candidate),
                alternate_equal=torch.equal(changed, expected),
                previous_output_retained=torch.equal(before, candidate),
            )
        )
        return

    from vc_attention import vc_attention

    for label, smooth, order in [("early", True, video_permutation(v, start, stop)), ("late", False, None)]:

        def call():
            return vc_attention(
                q, k, v, smooth=smooth, permutation=order, native_preprocess=True, fused_qk=True, three_pass=True
            )

        timing, result = measure(call, repeats=5)
        row = dict(
            kind="vc",
            stage=label,
            shape=list(q.shape),
            timing=timing,
            finite=bool(torch.isfinite(result).all()),
            repeatable=torch.equal(result, call()),
            build=os.environ["H3_VC_BUILD"],
        )
        if args.reference:
            reference = torch.load(Path(args.reference) / f"{label}.pt", weights_only=True).cuda()
            row["reference"] = compare(result, reference)
        torch.save(result.cpu(), output / f"{label}.pt")
        emit(row)


if __name__ == "__main__":
    main()
