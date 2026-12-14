"""Validate native attention/packet forwards and their declared surrogate gradients."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from attention import attention_kernel
from native_arithmetic import prepare_qk
from recovery_forward import _VC, _Packet, _QKRope
from transport_precision import pack, unpack


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(8103)
    torch.backends.cuda.matmul.allow_tf32 = False
    checks = []
    for precision in ("int8", "bf16"):
        source = torch.randn(257, 3, 4, 128, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        value = _Packet.apply(source, precision)
        with torch.no_grad():
            shaped = source[None]
            expected = unpack(pack(shaped, precision), shaped.shape, source.dtype, precision)[0]
        assert torch.equal(value, expected)
        gradient = torch.randn_like(value)
        value.backward(gradient)
        assert torch.equal(source.grad, gradient)
        checks.append(dict(name=f"packets-{precision}", forward_exact=True, identity_backward_exact=True))

    qkv = torch.randn(257, 3, 4, 128, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    rope = torch.randn(1, 257, 1, 48, 2, 2, device="cuda", dtype=torch.bfloat16)
    module = SimpleNamespace(
        head_dim=128,
        q_norm=torch.nn.RMSNorm(128).cuda().bfloat16().requires_grad_(False),
        k_norm=torch.nn.RMSNorm(128).cuda().bfloat16().requires_grad_(False),
        h3_arithmetic_config=dict(implementation="fused"),
    )
    with torch.no_grad():
        expected = prepare_qk(module, qkv.clone(), rope)
    actual = _QKRope.apply(qkv, rope, module)
    assert torch.equal(actual, expected)
    actual.float().square().mean().backward()
    assert torch.isfinite(qkv.grad).all() and qkv.grad.abs().max() > 0
    checks.append(dict(name="native-qk-rope", forward_exact=True, gradient_finite_nonzero=True))

    layout = SimpleNamespace(
        segments=[(0, 128, "text"), (128, 1920, "video"), (1920, 2048, "audio")], signature=(128, 1, 8, 224, 64)
    )
    for step in (0, 2):
        module = SimpleNamespace(h3_attention_config=dict(backend="vc", sol_end_step=6))
        options = dict(h3_step=step, h3_steps=8, minimax_h3_layout=layout)
        inputs = [torch.randn(2048, 4, 128, device="cuda", dtype=torch.bfloat16).requires_grad_(True) for _ in range(3)]
        with torch.no_grad():
            expected = attention_kernel(module, *inputs, options)
        actual = _VC.apply(*inputs, module, options)
        assert torch.equal(actual, expected)
        actual.float().square().mean().backward()
        assert all(torch.isfinite(t.grad).all() and t.grad.abs().max() > 0 for t in inputs)
        checks.append(dict(name=f"VC-step-{step}", forward_exact=True, surrogate_gradient_finite_nonzero=True))
    a.output.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
