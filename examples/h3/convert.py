"""Convert H3 denoiser linears; independent workers own disjoint blocks."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from runtime import LINEARS
from safetensors import safe_open
from safetensors.torch import save_file

from nunchaku.quantization.svdq_fp4 import convert_linear


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.assemble:
        manifests = []
        for index in range(50):
            manifests.append(json.loads((output / f"block-{index:02d}.json").read_text()))
            if manifests[-1]["rank"] != args.rank:
                raise ValueError("Mixed ranks in checkpoint")
        with safe_open(args.checkpoint, framework="pt") as f:
            remainder = {
                k: f.get_tensor(k)
                for k in f.keys()
                if not (
                    k.startswith("blocks.")
                    and any(k.endswith("." + n + ".weight") or k.endswith("." + n + ".bias") for n in LINEARS)
                )
            }
        save_file(remainder, str(output / "unquantized.safetensors"))
        manifest = {
            "format": "experimental_h3_svdq_nvfp4_v1",
            "rank": args.rank,
            "blocks": manifests,
            "source_checkpoint": str(Path(args.checkpoint).resolve()),
            "calibration_stats_sha256": hashlib.sha256(Path(args.stats).read_bytes()).hexdigest(),
            "unquantized": "unquantized.safetensors",
            "attention": "unchanged BF16",
            "scope": list(LINEARS),
            "algorithm": "smoothed rank-r randomized SVD, group-16 FP4 residual",
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(
            json.dumps({"assembled": str(output), "bytes": sum(p.stat().st_size for p in output.glob("*.safetensors"))})
        )
        return
    if not 0 <= args.worker < args.workers:
        raise ValueError("Worker index must be within the number of workers")
    stats = torch.load(args.stats, weights_only=True)
    with safe_open(args.checkpoint, framework="pt") as f:
        for index in range(args.worker, 50, args.workers):
            start = time.perf_counter()
            packed, metrics = {}, {}
            for name in LINEARS:
                prefix = f"blocks.{index}.{name}"
                weight = f.get_tensor(prefix + ".weight").cuda()
                bias = f.get_tensor(prefix + ".bias").cuda() if prefix + ".bias" in f.keys() else None
                result = convert_linear(weight, bias, stats[prefix], rank=args.rank, seed=index)
                packed.update({name + "." + k: v.cpu().contiguous() for k, v in result.layer.state_dict().items()})
                metrics[name] = result.metrics
                del result, weight, bias
            path = output / f"block-{index:02d}.safetensors"
            temp = path.with_suffix(".partial")
            save_file(packed, str(temp))
            temp.replace(path)
            row = {
                "block": index,
                "rank": args.rank,
                "seconds": time.perf_counter() - start,
                "metrics": metrics,
                "bytes": path.stat().st_size,
            }
            (output / f"block-{index:02d}.json").write_text(json.dumps(row, indent=2))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
