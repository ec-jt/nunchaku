"""Full-resolution 8-to-4 PDD progressive-distillation pilot using FourTune linears.

This uses paired teacher endpoints, not FourTune's published FLUX pi-Flow run.
The small conditioning set is a feasibility pilot, never a production-quality claim.
"""

import argparse
import json
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


def train_attention(self, x, rope_freqs=None, transformer_options=None):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    n = x.shape[0]
    q, k, v = self.qkv_proj(x).reshape(n, 3, self.heads, self.head_dim).unbind(1)

    def norm_rope(z, norm):
        z = (z.float() * torch.rsqrt(z.float().square().mean(-1, keepdim=True) + norm.eps) * norm.weight.float()).to(
            z.dtype
        )
        if rope_freqs is None:
            return z
        table = rope_freqs[0, :, 0]
        half = table.shape[-3]
        a, b = z[..., :half], z[..., half : 2 * half]
        c, s = table[..., 0, 0].unsqueeze(1), table[..., 1, 0].unsqueeze(1)
        return torch.cat((a * c - b * s, a * s + b * c, z[..., 2 * half :]), -1)

    q, k = norm_rope(q, self.q_norm), norm_rope(k, self.k_norm)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        )
    return self.out_proj(out.squeeze(0).transpose(0, 1).reshape(n, -1))


def train_block(self, x, t_emb, segments, rope_freqs, transformer_options=None):
    from comfy.ldm.minimax.model import _mod_row

    shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln_proj(t_emb)

    def norm(value, module):
        return (
            value.float()
            * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + module.eps)
            * module.weight.float()
        ).to(value.dtype)

    def mod(value, shift, scale):
        return torch.cat(
            [
                value[a:b] * (1 + _mod_row(scale, row, value.dtype)) + _mod_row(shift, row, value.dtype)
                for a, b, row in segments
            ]
        )

    def gate(value, other, gates):
        return torch.cat([value[a:b] + other[a:b] * _mod_row(gates, row, value.dtype) for a, b, row in segments])

    h = mod(norm(x, self.norm1), shift1, scale1)
    x = gate(x, self.attn(h, rope_freqs, transformer_options), gate1)
    h = mod(norm(x, self.norm2), shift2, scale2)
    # Independent chunks keep the large MLP activation bounded without in-place writes.
    parts = [self.mlp(part) for part in h.split(4096)]
    return gate(x, torch.cat(parts), gate2)


def train_blocks(self, h, t_emb, segments, layout, transformer_options):
    from comfy.ldm.minimax.model import rope_rotation_table

    rope = rope_rotation_table(self.rope_freqs(layout.position_ids, h.device), h.dtype)
    if torch.is_grad_enabled():
        h = h.detach().requires_grad_(True)
    cache = {}
    for index, block in enumerate(self.blocks):
        device = next(block.parameters()).device
        if device not in cache:
            cache[device] = (
                t_emb.to(device),
                rope.to(device),
                [(a, b, r.to(device) if isinstance(r, torch.Tensor) else r) for a, b, r in segments],
            )
        emb, rotation, local_segments = cache[device]
        options = dict(transformer_options, block_index=index)
        h = h.to(device)

        def run(value, block=block, emb=emb, rotation=rotation, local_segments=local_segments, options=options):
            with torch.cuda.device(value.device):
                return block(value, emb, local_segments, rotation, transformer_options=options)

        h = checkpoint(run, h, use_reentrant=True, preserve_rng_state=False) if torch.is_grad_enabled() else run(h)
    return h.to(next(self.final_layer.parameters()).device)


def grids(device, n=8):
    from comfy.ldm.minimax.model import time_shift_sigma

    base = torch.linspace(1, 0, n + 1, device=device)
    return time_shift_sigma(base, 1, 12), time_shift_sigma(base, 1, 3)


@torch.no_grad()
def capture(model, conditions, output, devices, indices):
    output.mkdir(parents=True, exist_ok=True)
    vg, ag = grids(devices[0])
    for index in indices:
        condition = conditions[index]
        generator = torch.Generator().manual_seed(1000 + index)
        video = torch.randn((1, 24, 37, 48, 84), generator=generator).to(devices[0])
        audio = torch.randn((1, 32, 2, 207), generator=generator).to(devices[0])
        context = model.preprocess_text_embeds(condition["context"].to(devices[0], torch.bfloat16))
        for step in range(8):
            if step % 2 == 0:
                initial = [video.cpu(), audio.cpu()]
            out = model(
                [video, audio],
                vg[step : step + 1] * 1000,
                context,
                transformer_options=dict(sample_sigmas=vg, h3_step=step, h3_steps=8),
                minimax_payload=dict(text_token_tags=condition["tags"].to(devices[0])),
            )
            video = video + out[0].float() * (vg[step + 1] - vg[step])
            audio = audio + out[1].float() * (ag[step + 1] - ag[step])
            if step % 2 == 1:
                record = dict(
                    initial=initial,
                    endpoint=[video.cpu(), audio.cpu()],
                    index=index,
                    step=step - 1,
                    split="calibration" if index < 3 else "heldout",
                    teacher="BF16 PDD dense attention",
                    workload=dict(width=1344, height=768, frames=124, steps=8, seed=1000 + index),
                )
                torch.save(record, output / f"p{index}-s{step-1}.pt")
                print(json.dumps(dict(captured=index, step=step - 1)), flush=True)


@torch.no_grad()
def export(model, root, output):
    from convert_fp6 import sha256

    from nunchaku.lora.flux.packer import NunchakuWeightPacker
    from nunchaku.models.fourtune import FourTuneLinear

    source = json.loads((root / "models/h3-pdd-full-svdq-r32/manifest.json").read_text())
    entries = {}
    output.mkdir(parents=True, exist_ok=True)
    for name, module in model.named_modules():
        if not isinstance(module, FourTuneLinear):
            continue
        layer = module.forward_layer
        # Export only small factors; no residual weight reconstruction is needed.
        packer = NunchakuWeightPacker(4)
        down = torch.cat((module.down, module.lora_down), 0)
        up = torch.cat((module.up, module.lora_up), 1)
        state = {k: v.detach().cpu().contiguous() for k, v in layer.state_dict().items()}
        state["proj_down"] = packer.pack_lowrank_weight(down, down=True).cpu().contiguous()
        state["proj_up"] = packer.pack_lowrank_weight(up, down=False).cpu().contiguous()
        filename = name + ".safetensors"
        save_file(state, str(output / filename))
        entries[name] = dict(
            file=filename,
            in_features=module.in_features,
            out_features=module.out_features,
            rank=down.shape[0],
            weight_global_scale=layer.wtscale,
            sha256=sha256(output / filename),
        )
    if len(entries) != 200:
        raise RuntimeError("Incomplete FourTune export")
    source.update(
        layers=entries,
        format="h3_fourtune_progressive_pilot_v1",
        student_nfe=4,
        training_scope="small-data full-resolution 8-to-4 progressive distillation pilot; not pi-Flow",
    )
    (output / "manifest.json").write_text(json.dumps(source, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--mode", choices=["capture", "train"], required=True)
    p.add_argument("--iterations", type=int, default=32)
    p.add_argument("--indices", default="0,1,2,3")
    args = p.parse_args()
    root = Path(args.root)
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.model_management
    from runtime import LINEARS, load_model

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2701)
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    conditions = torch.load(root / "artifacts/conditioning.pt", weights_only=True)
    folder = root / "artifacts/delta-fourtune-vc/distillation"
    if args.mode == "capture":
        model = load_model(
            str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
            devices,
            pdd_adapter=str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
            pdd_time_embedder=str(root / "models/pdd/time_embedder.safetensors"),
        )
        capture(model, conditions, folder, devices, [int(i) for i in args.indices.split(",")])
        return
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        devices,
        str(root / "models/h3-svdq-fp4-r32"),
        (),
        str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
        str(root / "models/pdd/time_embedder.safetensors"),
        svdq_dir=str(root / "models/h3-pdd-full-svdq-r32"),
    )
    from convert_fp6 import pdd_factors

    from nunchaku.models.fourtune import FourTuneLinear

    adapter_path = root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"
    adapter = load_file(str(adapter_path))
    with safe_open(str(adapter_path), framework="pt") as f:
        metadata = f.metadata()
    adapter_scale = float(metadata["lora_alpha"]) / int(metadata["lora_rank"])
    for index, block in enumerate(model.blocks):
        for name in LINEARS:
            parent, child = name.rsplit(".", 1)
            base = block.get_submodule(name)
            device = base.qweight.device
            with safe_open(str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"), framework="pt") as f:
                reference = f.get_tensor(f"blocks.{index}.{name}.weight").to(device)
            down, up = pdd_factors(adapter, index, name, adapter_scale)
            reference = (reference.float() + up.to(device).float() @ down.to(device).float()).bfloat16()
            setattr(block.get_submodule(parent), child, FourTuneLinear(base, rank=64, reference_weight=reference))
            del reference, base, down, up
        block.attn.forward = types.MethodType(train_attention, block.attn)
        block.forward = types.MethodType(train_block, block)
        print(json.dumps(dict(prepared_block=index)), flush=True)
    del adapter
    model._run_blocks = types.MethodType(train_blocks, model)
    comfy.model_management.in_training = True
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0)
    training = [torch.load(p, weights_only=True) for p in sorted(folder.glob("p[012]-s*.pt"))]
    heldout = [torch.load(p, weights_only=True) for p in sorted(folder.glob("p3-s*.pt"))]
    if not training or len(heldout) != 4:
        raise ValueError("Missing teacher records")
    vg, ag = grids(devices[0])
    student_grid = vg[::2]
    contexts = {}
    with torch.no_grad():
        for index in range(4):
            contexts[index] = model.preprocess_text_embeds(conditions[index]["context"].to(devices[0], torch.bfloat16))

    def loss_for(record):
        index, step = record["index"], record["step"]
        inputs = [x.to(devices[0]) for x in record["initial"]]
        endpoint = [x.to(devices[0]) for x in record["endpoint"]]
        result = model(
            inputs,
            vg[step : step + 1] * 1000,
            contexts[index],
            transformer_options=dict(sample_sigmas=student_grid, h3_step=step // 2, h3_steps=4),
            minimax_payload=dict(text_token_tags=conditions[index]["tags"].to(devices[0])),
        )
        losses = []
        for x, y, pred, grid in zip(inputs, endpoint, result, (vg, ag)):
            target = (y - x) / (grid[step + 2] - grid[step])
            losses.append((pred.float() - target).square().mean() / target.square().mean().clamp_min(1e-6))
        return sum(losses) / 2

    def report(record):
        with (folder / "training.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    with torch.no_grad():
        report(dict(heldout_before=[float(loss_for(r)) for r in heldout]))
    for iteration in range(args.iterations):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        record = training[iteration % len(training)]
        loss = loss_for(record)
        loss.backward()
        norms = []
        for device in devices:
            group = [p for p in params if p.device == device]
            norms.append(float(torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)))
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite student loss")
        optimizer.step()
        report(
            dict(
                iteration=iteration,
                loss=float(loss.detach()),
                prompt=record["index"],
                step=record["step"],
                seconds=time.perf_counter() - start,
                gradient_norms=norms,
                native_backward_calls=sum(
                    m.calls["backward"] for m in model.modules() if isinstance(m, FourTuneLinear)
                ),
            )
        )
        if iteration % 8 == 7:
            torch.save(
                {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
                folder / "adapters-latest.pt",
            )
    with torch.no_grad():
        report(dict(heldout_after=[float(loss_for(r)) for r in heldout]))
    export(model, root, root / "models/h3-fourtune-pilot-4step")


if __name__ == "__main__":
    main()
