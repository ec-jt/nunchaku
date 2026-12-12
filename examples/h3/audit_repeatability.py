"""Locate run-to-run variation within calibrated quantization and GEMMs."""

import argparse
import json
from pathlib import Path

import torch
from calibrated_runtime import read_layer


def compare(a, b):
    x, y = a.float(), b.float()
    return dict(
        equal=bool(torch.equal(a.view(torch.uint8), b.view(torch.uint8))),
        relative_rmse=float((x - y).norm() / x.norm().clamp_min(1e-30)),
        max_absolute=float((x - y).abs().max()),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    records = []
    for folder in ["h3-pdd-full-svdq-r32", "h3-decoder-full-svdq-r32"]:
        directory = Path(a.root) / "models" / folder
        entries = json.loads((directory / "manifest.json").read_text())["layers"]
        names = list(entries)
        for name in [names[0], names[len(names) // 2], names[-1]]:
            layer = read_layer(directory, name, entries[name]).cuda()
            torch.manual_seed(91)
            x = torch.randn(1024, layer.in_features, device="cuda", dtype=layer.proj_up.dtype)
            quant = [layer.quantize(x) for _ in range(3)]
            outputs = [layer(x) for _ in range(3)]
            frozen = [layer.forward_quant(*quant[0]) for _ in range(3)]
            record = dict(
                folder=folder,
                layer=name,
                shape=list(x.shape),
                quant=[compare(quant[0][i], quant[j][i]) for i in range(3) for j in [1, 2]],
                output=[compare(outputs[0], v) for v in outputs[1:]],
                frozen_quant_output=[compare(frozen[0], v) for v in frozen[1:]],
            )
            records.append(record)
            print(json.dumps(record), flush=True)
            del layer, x, quant, outputs, frozen
    Path(a.output).write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
