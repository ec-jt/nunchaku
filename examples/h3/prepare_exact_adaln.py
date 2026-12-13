"""Cache released BF16 AdaLN + PDD outputs for the fixed eight-step T2VA schedule."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from safetensors import safe_open
from safetensors.torch import load_file, save_file


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--student", choices=("pdd", "smd"), default="pdd")
    p.add_argument("--comfy", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, args.comfy)
    from comfy.ldm.minimax.model import time_shift_sigma

    source = Path(args.model) / "transformer"
    index = json.loads((source / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        with safe_open(source / index[name], framework="pt") as f:
            return f.get_tensor(name)

    time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0).cuda()
    embed = TimestepEmbedding(in_channels=256, time_embed_dim=5376, out_dim=2688).cuda()
    embed.load_state_dict({key: read("time_embedder." + key).cuda() for key in embed.state_dict()}, strict=True)
    adapter = load_file(args.adapter)
    sigma = torch.linspace(1, 0, 9, device="cuda")
    video = time_shift_sigma(sigma, 1, 12)
    audio = time_shift_sigma(sigma, 1, 3)
    if args.student == "smd":
        from smd import sigma_grids

        video, audio = sigma_grids("cuda")
    groups = []
    for step in range(8):
        native = torch.stack((1 - video[step], 1 - audio[step])).unique().sort().values
        carried_video = (video[step] * 1000) / 1000
        current = torch.stack((1 - carried_video, 1 - time_shift_sigma(carried_video, 12, 3))).unique().sort().values
        for name, times in (("native", native), ("current", current)):
            groups.append(dict(step=step, implementation=name, times=times.cpu().tolist()))
    labels = sorted({t for group in groups for t in group["times"]})
    embeddings = []
    for group in groups:
        times = torch.tensor(group["times"], device="cuda", dtype=torch.float32)
        embeddings.append(F.silu(embed(time_proj(times))).to(torch.bfloat16))
    state = {
        "times": torch.tensor(labels, dtype=torch.float32),
        "video_sigmas": video.cpu(),
        "audio_sigmas": audio.cpu(),
    }
    checked = 0
    for block in list(range(50)) + [None]:
        prefix = f"transformer_blocks.{block}.adaln_proj.linear" if block is not None else "norm_out.linear"
        weight, bias = read(prefix + ".weight").cuda(), read(prefix + ".bias").cuda()
        assert weight.dtype == bias.dtype == torch.bfloat16
        down = up = None
        if block is not None and args.student == "pdd":
            down, up = adapter[prefix + ".lora_down"].cuda().bfloat16(), adapter[prefix + ".lora_up"].cuda().bfloat16()
        rows = {}
        for group, x in zip(groups, embeddings, strict=True):
            result = F.linear(x, weight, bias)
            if down is not None:
                # Native helper: alpha/rank = 64/64. Both branches round to BF16 before the BF16 add.
                result = result + F.linear(F.linear(x, down), up)
            for t, row in zip(group["times"], result, strict=True):
                if t in rows:
                    assert torch.equal(rows[t], row), f"Batch-dependent AdaLN output: {prefix}, t={t}"
                rows[t] = row.clone()
            checked += 1
        name = f"blocks.{block}.table" if block is not None else "final.table"
        state[name] = torch.stack([rows[t] for t in labels]).cpu()
        print(json.dumps({"block": block, "labels": len(labels), "shape": list(state[name].shape)}), flush=True)
        del weight, bias, down, up, rows, result
    adapter_hash = hashlib.sha256(Path(args.adapter).read_bytes()).hexdigest()
    if args.student == "pdd":
        assert adapter_hash == "0b29be7042d883970eb0c20774a9ba03d95669ed80a721bb4d21be8ea0d0a196"
    elif len(adapter) != 624 or any(".lora_" not in key for key in adapter):
        raise ValueError("SMD cache requires the complete released adapter without AdaLN replacements")
    metadata = dict(
        version=1,
        student=args.student,
        task="t2va",
        nfe=8,
        shifts=[12, 3],
        adapter_sha256=adapter_hash,
        model_revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
        time_groups=groups,
        labels=labels,
        direct_projection_groups=checked,
        duplicate_rows_exact=True,
        bytes=sum(t.numel() * t.element_size() for t in state.values()),
        precision="Native FP32 time embedding and SiLU, BF16 base projections; separate PDD update only for PDD",
    )
    save_file(state, output / "tables.safetensors", metadata={"adapter_sha256": adapter_hash, "task": "t2va"})
    metadata["tables_sha256"] = hashlib.sha256((output / "tables.safetensors").read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
