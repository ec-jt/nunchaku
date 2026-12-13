"""Compare sampled compressed AdaLN projections with pinned original BF16 tensors.

This is an operator audit, not evidence of perceptual equivalence. Only selected
layers are downloaded. Range responses, shapes and tensor hashes are recorded.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from prepare_pdd import BASE_REPO, BASE_REVISION
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def fetch(url, first, last):
    r = requests.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=180)
    r.raise_for_status()
    if (
        r.status_code != 206
        or len(r.content) != last - first + 1
        or not r.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/")
    ):
        raise RuntimeError("Range response does not match the requested tensor")
    return r.content


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--time-embedder", required=True)
    p.add_argument("--comfy", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--blocks", default="0,24,49")
    args = p.parse_args()
    sys.path.insert(0, args.comfy)
    import comfy.ops
    from comfy.ldm.minimax.model import TimeEmbedder, time_shift_sigma

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    state = load_file(args.time_embedder)
    embed = TimeEmbedder(
        state["proj_in.weight"].shape[1],
        state["proj_in.weight"].shape[0],
        state["proj_out.weight"].shape[0],
        dtype=torch.float32,
        operations=comfy.ops.manual_cast,
    )
    embed.load_state_dict(state, strict=True)
    embed.cuda()
    # All video and audio time labels on the deployed eight-evaluation grid.
    sigma = torch.linspace(1, 0, 9, device="cuda")[:-1]
    video = time_shift_sigma(sigma, 1, 12)
    t = torch.cat([1 - video, 1 - time_shift_sigma(video, 12, 3)]).unique().sort().values
    activated = F.silu(embed(t)).to(torch.bfloat16)
    base = f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REVISION}/FL2VA/transformer/"
    response = requests.get(base + "model.safetensors.index.json", timeout=30)
    response.raise_for_status()
    mapping = response.json()["weight_map"]
    layers = [f"blocks.{int(i)}.adaln_proj.linear" for i in args.blocks.split(",")]
    layers.append("final_layer.adaln_proj.linear")
    report = dict(repo=BASE_REPO, revision=BASE_REVISION, timesteps=t.cpu().tolist(), layers=[])
    headers = {}
    with safe_open(args.checkpoint, framework="pt") as source:
        table = source.get_tensor("adaln_t_table").cuda()
        pos = t.clamp(0, 1) * (len(table) - 1)
        i0 = pos.floor().long().clamp(max=len(table) - 2)
        coordinates = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
        for name in layers:
            original, hashes = {}, {}
            cache = output / (name + ".safetensors")
            if cache.exists():
                original = load_file(str(cache))
                hashes = json.loads(cache.with_suffix(".hashes.json").read_text())
            else:
                for suffix in ("weight", "bias"):
                    key = name + "." + suffix
                    shard = mapping[key]
                    if shard not in headers:
                        size = struct.unpack("<Q", fetch(base + shard, 0, 7))[0]
                        if not 0 < size < 100_000_000:
                            raise ValueError("Invalid header")
                        headers[shard] = (size, json.loads(fetch(base + shard, 8, size + 7)))
                    size, header = headers[shard]
                    item = header[key]
                    first, stop = item["data_offsets"]
                    raw = fetch(base + shard, 8 + size + first, 8 + size + stop - 1)
                    original[suffix] = (
                        torch.frombuffer(
                            bytearray(raw), dtype={"BF16": torch.bfloat16, "F32": torch.float32}[item["dtype"]]
                        )
                        .reshape(item["shape"])
                        .clone()
                    )
                    hashes[key] = dict(
                        sha256=hashlib.sha256(raw).hexdigest(), shard=shard, dtype=item["dtype"], shape=item["shape"]
                    )
                save_file(original, str(cache))
                cache.with_suffix(".hashes.json").write_text(json.dumps(hashes, indent=2))
            ref = F.linear(activated, original["weight"].cuda(), original["bias"].cuda()).float()
            weight, bias = (source.get_tensor(name + "." + s).cuda() for s in ("weight", "bias"))
            compressed = comfy.ops.manual_cast.Linear(
                weight.shape[1], weight.shape[0], dtype=weight.dtype, device="meta"
            )
            compressed.load_state_dict({"weight": weight, "bias": bias}, assign=True)
            actual = compressed(coordinates).float()
            error = actual - ref
            row = dict(
                name=name,
                original=hashes,
                compressed_dtype=str(weight.dtype),
                compressed_compute_dtype=str(coordinates.dtype),
                relative_l2=(error.norm() / ref.norm()).item(),
                max_abs=error.abs().max().item(),
                rms_ref=ref.square().mean().sqrt().item(),
                per_time_relative_l2=(error.norm(dim=1) / ref.norm(dim=1)).tolist(),
            )
            report["layers"].append(row)
            print(json.dumps(row), flush=True)
    (output / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
