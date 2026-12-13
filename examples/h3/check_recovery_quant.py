"""Native FP4 forward/gradient/export contract checks on actual H3 layers."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from calibrated_runtime import read_layer
from native_mlp_fusion import forward, interleave
from recovery_quant import RecoveryLinear, native_train_mlp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.environ["H3_STABLE_LOWRANK"] = "1"
    torch.manual_seed(8103)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = a.root / "models/h3-smd-native-best-r32"
    manifest = json.loads((folder / "manifest.json").read_text())
    checks = []
    for family in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
        name = "blocks.0." + family
        base = read_layer(folder, name, manifest["layers"][name]).cuda()
        x = torch.randn(257, base.in_features, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            reference = base(x)
        module = RecoveryLinear(base)
        actual = module(x.requires_grad_(True))
        assert torch.equal(actual, reference), name
        loss = actual.float().square().mean()
        loss.backward()
        assert all(torch.isfinite(t.grad).all() and t.grad.abs().max() > 0 for t in (x, module.down, module.up))
        optimizer = torch.optim.AdamW([module.down, module.up], lr=1e-3, weight_decay=0)
        optimizer.step()
        trained = module(x)
        with torch.no_grad():
            packed = base(x)
        assert torch.equal(trained, packed), name
        assert not torch.equal(trained, reference), name
        checks.append(
            dict(
                name=name, original_forward_exact=True, gradient_finite_nonzero=True, updated_packed_forward_exact=True
            )
        )
        del base, module, x, actual, reference, loss, trained, packed, optimizer
        torch.cuda.empty_cache()
    names = ["blocks.0.mlp.fc1", "blocks.0.mlp.fc2"]
    layers = [read_layer(folder, name, manifest["layers"][name]).cuda() for name in names]
    interleave(layers[0])
    x = torch.randn(257, layers[0].in_features, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = forward(SimpleNamespace(fc1=layers[0], fc2=layers[1]), x)
    module = SimpleNamespace(fc1=RecoveryLinear(layers[0]), fc2=RecoveryLinear(layers[1]))
    result = native_train_mlp(module, x.requires_grad_(True))
    assert torch.equal(result, expected)
    result.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(
        torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
        for layer in (module.fc1, module.fc2)
        for p in (layer.down, layer.up)
    )
    checks.append(dict(name="native_fused_swiglu", forward_exact=True, gradient_finite_nonzero=True))
    a.output.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
