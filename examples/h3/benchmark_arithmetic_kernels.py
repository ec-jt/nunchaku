"""Untimed-input-copy CUDA-event costs at the observed SP7 token/head shape."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from native_arithmetic import gated_residual, normalize_qk, prepare_qk
from native_arithmetic_packet import pack
from safetensors import safe_open
from transport_kernels import pack_int8


def measure(call, reset):
    for _ in range(5):
        reset()
        call()
    values = []
    for _ in range(20):
        reset()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        call()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return {"median_ms": statistics.median(values), "range_ms": [min(values), max(values)], "samples_ms": values}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.root / "ComfyUI"))
    import comfy_kitchen as ck

    torch.set_num_threads(1)
    torch.manual_seed(99)
    config = json.loads((args.root / "models/native-diffusers/transformer/config.json").read_text())
    heads, width, epsilon = config["num_attention_heads"], config["hidden_size"], config["qk_norm_eps"]
    trace = torch.load(args.root / "artifacts/native-parity/native-trace/captures/p4-s0-b0.pt", weights_only=True)
    assert trace["hidden_states"].shape[-1] == width and config["attention_head_dim"] == 128
    tokens = math.ceil(trace["hidden_states"].shape[1] / 7)
    c, s = [a[:tokens, :48].cuda() for a in trace["rope"]]
    rope = torch.stack((c, -s, s, c), -1).reshape(1, tokens, 1, 48, 2, 2).bfloat16()
    with safe_open(args.root / "models/minimax_h3_fl2va_pruned_bf16.safetensors", framework="pt") as weights:
        norms = [
            SimpleNamespace(weight=weights.get_tensor(f"blocks.0.attn.{axis}_norm.weight").cuda(), eps=epsilon)
            for axis in ("q", "k")
        ]
    module = SimpleNamespace(head_dim=128, q_norm=norms[0], k_norm=norms[1])
    original = torch.randn(tokens, 3, heads, 128, device="cuda", dtype=torch.bfloat16)
    qkv = original.clone()
    qk = {
        "port": measure(
            lambda: ck.rms_rope_split_half_(
                qkv[:, 0][None], qkv[:, 1][None], rope, norms[0].weight, norms[1].weight, epsilon=epsilon, rot_dim=96
            ),
            lambda: qkv.copy_(original),
        )
    }
    for implementation in ("torch", "fused"):
        module.h3_arithmetic_config = {"implementation": implementation}
        qk[implementation] = measure(lambda: prepare_qk(module, qkv, rope), lambda: qkv.copy_(original))

    def separate_packet():
        prepare_qk(module, qkv, rope)
        view = qkv.reshape(tokens, 3, 7, 8, 128).permute(2, 0, 1, 3, 4)
        return [pack_int8(view[:, :, :, start : start + 4]) for start in (0, 4)]

    def fused_packet():
        normalized = normalize_qk(module, qkv)
        return [pack(qkv, normalized, rope, 7, start, start + 4) for start in (0, 4)]

    qkv.copy_(original)
    expected_packets = separate_packet()
    qkv.copy_(original)
    assert all(torch.equal(a, b) for a, b in zip(expected_packets, fused_packet()))
    packet = {
        "separate": measure(separate_packet, lambda: qkv.copy_(original)),
        "fused": measure(fused_packet, lambda: qkv.copy_(original)),
        "exact": True,
    }
    x, y = [torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    original_x = x.clone()
    gates = torch.randn(3, width, device="cuda", dtype=torch.bfloat16)
    segments = [(0, 128, 0), (128, 542, 1), (542, tokens, 2)]

    def port_gate():
        for start, stop, row in segments:
            x[start:stop].addcmul_(y[start:stop], gates[row])

    residual = {"port": measure(port_gate, lambda: x.copy_(original_x))}
    for implementation in ("torch", "fused"):
        residual[implementation] = measure(
            lambda: gated_residual(x, gates, y, segments, implementation), lambda: x.copy_(original_x)
        )
    args.output.write_text(
        json.dumps(
            {
                "scope": "Synthetic values at actual SP7 shape; input reset excluded, not full request latency",
                "tokens": tokens,
                "heads": heads,
                "hidden_size": width,
                "qk_epsilon": epsilon,
                "head_dim": 128,
                "qk": qk,
                "residual": residual,
                "packet": packet,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "qk_ms": {k: v["median_ms"] for k, v in qk.items()},
                "residual_ms": {k: v["median_ms"] for k, v in residual.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
