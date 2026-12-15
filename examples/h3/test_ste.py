"""Small reference derivatives and transport checks, separate from live validation."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from native_arithmetic import rotary
from rollout_adapter import delta
from ste_backward import attention_vjp, multiply, norm_vjp, swiglu_vjp, to_heads, to_sequence
from ste_objective import objective, target
from test_motion_loss import sample
from train_ste import correction_grad


def test_gate_up_adjoint():
    torch.manual_seed(30)
    gate, up = [torch.randn(7, 192, requires_grad=True) for _ in range(2)]
    g = torch.randn_like(up)
    expected = torch.autograd.grad(F.silu(gate) * up, (gate, up), g)
    packed = torch.stack([v.reshape(7, 3, 64) for v in [gate, up]], 2).flatten(1)
    torch.testing.assert_close(swiglu_vjp(packed, g), torch.cat(expected, 1))


def test_norm_and_modulation():
    x = torch.randn(8, 16, requires_grad=True)
    norm = torch.nn.RMSNorm(16, eps=1e-6)
    table = torch.randn(3, 16)
    parts = [(0, 3, 2), (3, 8, 1)]
    y = norm(x) * (1 + table[[2] * 3 + [1] * 5])
    g = torch.randn_like(x)
    expected = torch.autograd.grad(y, x, g)[0]
    torch.testing.assert_close(norm_vjp(x, norm, multiply(g, table, parts, 1.0)), expected)


def test_partial_shards():
    x = torch.randn(10, 3, 8, 16)
    y = to_sequence(to_heads(x, 9, 1), 10, 1)
    assert torch.equal(x[:9], y[:9]) and torch.count_nonzero(y[9:]) == 0


def test_sp7_attention_layout(monkeypatch):
    import ste_backward

    # Last shard has two padded tokens. Simulate both collectives, including
    # ordering of Q, K and V on distinct heads and the reverse exchange.
    world, length = 7, 6
    x = torch.arange(40 * 3 * 14 * 4).view(40, 3, 14, 4)
    padded = F.pad(x, (0, 0, 0, 0, 0, 0, 0, 2))
    shards = list(padded.chunk(world, 0))
    heads = list(x.chunk(world, 2))

    def exchange(forward, inputs):
        plans = []

        def collect(block):
            plans.append(block)
            return block

        monkeypatch.setattr(ste_backward, "swap", collect)
        for part in inputs:
            forward(part)
        all_out = torch.stack(plans).transpose(0, 1)
        outputs = []
        for part, messages in zip(inputs, all_out):
            monkeypatch.setattr(ste_backward, "swap", lambda block: messages.contiguous())
            outputs.append(forward(part))
        return outputs

    for actual, expected in zip(exchange(lambda block: to_heads(block, len(x), world), shards), heads):
        assert torch.equal(actual, expected)
    for actual, expected in zip(exchange(lambda block: to_sequence(block, length, world), heads), shards):
        assert torch.equal(actual, expected)


def test_readout_matches_online_and_preserves_zero():
    from ste_adapter import accumulate, bands, correct, endpoint

    rng = torch.Generator().manual_seed(843)
    x, v = [torch.randn((1, 4, 5, 8, 8), generator=rng) for _ in range(2)]
    sigma = torch.tensor(0.46)
    f = [bands(x, v, s) for s in torch.linspace(0.75, sigma, 5)]
    w = torch.randn((5, 3), generator=rng, requires_grad=True)
    state = 0
    for data, row in zip(f, w):
        state = accumulate(state, data, row)
    pred = torch.add(x, correct(v, state, sigma), alpha=-float(sigma))
    base = torch.add(x, v, alpha=-float(sigma))
    assert torch.equal(pred, endpoint(f, w, x, v, sigma)) and torch.equal(
        base, endpoint(f, torch.zeros_like(w), x, v, sigma)
    )
    assert (pred - base).abs().max() <= 0.06001
    assert (torch.autograd.grad(pred.square().mean(), w)[0].norm(dim=1) > 0).all()


def test_readout_guard(monkeypatch):
    from ste_adapter import Adapter

    monkeypatch.setenv("H3_ATTENTION", "vc")
    model = SimpleNamespace(h3_smd_config={})
    for key in ("refs", "keyframes", "cond_video_latents", "cond_audio_latents"):
        with pytest.raises(ValueError):
            Adapter.sample(None, None, model, {key: [1]}, steps=8)
    with pytest.raises(ValueError):
        Adapter.sample(None, None, model, {}, steps=7)


def test_head_derivative():
    x = torch.randn(1, 4, 6, 6, 6)
    v = torch.randn_like(x)
    g = torch.randn_like(x)
    u = torch.randn(2, 3)
    for k in range(3, 7):
        d = correction_grad(x, v, 0.7, k, g)
        finite = ((delta(x, v, 0.7, k, 0.001 * u) - delta(x, v, 0.7, k, -0.001 * u)) * g).sum() / 0.002
        torch.testing.assert_close((d * u).sum(), finite, atol=0.00003, rtol=0.0001)


def test_objective_is_differentiable():
    base, teacher, track = sample()
    ref = target(base, teacher, track)
    x = base.detach().clone().requires_grad_()
    loss = objective(x, ref)
    g = torch.autograd.grad(loss, x)[0]
    assert torch.isfinite(g).all() and g.norm() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA flash attention")
def test_attention_adjoint():
    torch.manual_seed(9)
    n, h, d = 29, 4, 128
    norm = torch.nn.RMSNorm(d, eps=1e-6, device="cuda", dtype=torch.bfloat16)
    attn = SimpleNamespace(
        q_norm=norm,
        k_norm=norm,
        head_dim=d,
        heads=h,
        qkv_proj=torch.nn.Identity(),
        h3_arithmetic_config={"implementation": "torch"},
    )
    x = torch.randn(n, 3, h, d, device="cuda", dtype=torch.bfloat16)
    rope = torch.randn(1, n, 1, 48, 2, 2, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(n, h, d, device="cuda", dtype=torch.bfloat16)
    actual = attention_vjp(attn, x, rope, g, n - 1, 1)
    ref = x.float().requires_grad_()
    q, k, v = ref.unbind(1)
    q, k = [rotary(F.rms_norm(a, (d,), norm.weight.float(), 1e-6), rope) for a in (q, k)]
    q, k, v = [a[:-1].transpose(0, 1) for a in (q, k, v)]
    y = (q @ k.transpose(1, 2) / d**0.5).softmax(-1) @ v
    expected = torch.autograd.grad(y, ref, g[:-1].float().transpose(0, 1))[0].flatten(1)
    assert (actual.float() - expected).norm() / expected.norm() < 0.035
    assert torch.count_nonzero(actual[-1]) == 0
