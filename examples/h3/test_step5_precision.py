"""CPU checks for the matched SMD8 precision controls."""

from types import SimpleNamespace

import pytest
import torch
from runtime import LINEARS
from step5_precision import ARMS, StreamedLinear, precision, verify_prior


def toy():
    cfg = {"backend": "vc"}
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.mlp = torch.nn.Module()
    block.attn.h3_attention_config = cfg
    block.attn.h3_head_attention_modules = {(0, 4): SimpleNamespace(h3_attention_config=cfg)}
    layers = {}
    for name in LINEARS:
        family, leaf = name.split(".")
        setattr(getattr(block, family), leaf, torch.nn.Identity())
        layers[0, name] = torch.nn.Identity()
    return SimpleNamespace(blocks=[block], h3_attention_config=cfg), layers


@pytest.mark.parametrize("arm", ARMS)
def test_swaps_and_restoration(arm):
    model, layers = toy()
    block = model.blocks[0]
    before = {n: block.get_submodule(n) for n in LINEARS}
    chunk = block.attn.h3_head_attention_modules[0, 4]
    with pytest.raises(RuntimeError, match="abort probe"):
        with precision(model, layers, arm):
            assert chunk.h3_attention_config["backend"] == arm[2]
            for name in LINEARS:
                selected = arm[0 if name.startswith("attn.") else 1] == "bf16"
                expected = layers[0, name] if selected else before[name]
                assert block.get_submodule(name) is expected
            raise RuntimeError("abort probe")
    assert chunk.h3_attention_config["backend"] == "vc"
    assert all(block.get_submodule(n) is old for n, old in before.items())


def test_stale_head_cache():
    model, layers = toy()
    model.blocks[0].attn.h3_head_attention_modules[0, 4].h3_attention_config = {"backend": "vc"}
    with pytest.raises(AssertionError):
        with precision(model, layers, ("bf16", "bf16", "bf16")):
            pytest.fail("silently reused VC")
    assert model.h3_attention_config["backend"] == "vc"


def test_release_linear():
    calls = []
    w = torch.arange(15, dtype=torch.bfloat16).view(5, 3)

    def fetch(key):
        calls.append(key)
        return w

    old = SimpleNamespace(out_features=5, in_features=3, precision="nvfp4", bias=None)
    layer = StreamedLinear(SimpleNamespace(projection=fetch), "blocks.3.mlp.fc1", old)
    x = torch.eye(3, dtype=torch.bfloat16)
    for _ in range(2):
        assert torch.equal(layer(x), w.T)
    assert layer.calls == 2 and calls == ["blocks.3.mlp.fc1"]
    with pytest.raises(AssertionError):
        layer(x.float())


def test_prior_alignment():
    sites = ["input"] + [str(i) for i in range(1, 51)]
    prior = dict(
        changed_tokens=list(range(51)),
        changed_elements=list(range(51)),
        relative_l2=list(range(51)),
        video_velocity=0.02,
    )
    row = {key: ([v[0], 999] + v[1:] if isinstance(v, list) else v) for key, v in prior.items()}
    row["boundaries"] = ["input", "1.attended"] + sites[1:]
    verify_prior(row, prior)
    row["changed_tokens"][2] += 1
    with pytest.raises(AssertionError):
        verify_prior(row, prior)
