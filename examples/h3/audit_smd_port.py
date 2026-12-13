"""Compare every ported SMD projection with the actual released-loader export."""

import argparse
import json
import sys
from pathlib import Path

import torch
from runtime import LINEARS, load_model
from safetensors import safe_open
from smd import NativeSMDWeights, sigma_grids


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    sys.path[:0] = [str(root / "ComfyUI"), str(root / "models/smd8-t2va")]
    import comfy.cli_args
    from tools.infer_minimax_h3 import raw_sigma_grid, shifted_sigma_grid

    comfy.cli_args.args.cpu = True
    torch.set_num_threads(8)
    source = NativeSMDWeights(root / "models/smd8-t2va-fused/transformer")
    expected_grids = tuple(torch.tensor(shifted_sigma_grid(raw_sigma_grid(8, 0.5), s)) for s in (12, 3))
    assert all(torch.equal(a, b) for a, b in zip(sigma_grids(), expected_grids, strict=True))
    skeleton_keys = []
    with safe_open(root / "models/h3-svdq-fp4-r32/unquantized.safetensors", framework="pt") as skeleton:
        with safe_open(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors", framework="pt") as base:
            for key in skeleton.keys():
                assert torch.equal(skeleton.get_tensor(key), base.get_tensor(key)), key
                skeleton_keys.append(key)
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        [torch.device("cpu")],
        smd_root=str(root / "models/smd8-t2va"),
    )
    results = []
    for i, block in enumerate(model.blocks):
        for name in LINEARS:
            target = block.get_submodule(name)
            for suffix in ("weight", "bias"):
                actual = getattr(target, suffix)
                if actual is None:
                    continue
                expected = source.projection(f"blocks.{i}.{name}", suffix)
                equal = torch.equal(actual, expected)
                results.append(dict(name=f"blocks.{i}.{name}.{suffix}", exact=equal))
                assert equal, results[-1]
        print(json.dumps({"verified_block": i}), flush=True)
    for i, block in enumerate(model.token_refiner.blocks):
        prefix = f"token_refiner.refiner_blocks.{i}."
        for name, native in (
            ("attn.qkv_proj", None),
            ("attn.out_proj", "attn.to_out.0"),
            ("mlp.fc1", "ff.net.0.proj"),
            ("mlp.fc2", "ff.net.2"),
        ):
            target = block.get_submodule(name)
            for suffix in ("weight", "bias"):
                actual = getattr(target, suffix)
                if actual is None:
                    continue
                if native is None:
                    expected = torch.cat([source.tensor(prefix + f"attn.to_{axis}.{suffix}") for axis in "qkv"])
                else:
                    expected = source.tensor(prefix + native + "." + suffix)
                    if name == "mlp.fc1":
                        value, gate = expected.chunk(2, 0)
                        expected = torch.cat((gate, value))
                equal = torch.equal(actual, expected)
                results.append(dict(name=f"token_refiner.blocks.{i}.{name}.{suffix}", exact=equal))
                assert equal, results[-1]
    a.output.write_text(
        json.dumps(
            dict(
                schedule_exact=True,
                quantized_skeleton_exact=True,
                skeleton_tensor_count=len(skeleton_keys),
                projections=results,
                student=model.h3_smd_config,
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"verified_tensors": len(results), "all_exact": True}), flush=True)


if __name__ == "__main__":
    main()
