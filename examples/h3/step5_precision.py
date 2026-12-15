"""Replay one SMD8 denoiser evaluation under matched precision choices on SP7."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from policy_common import VALID, load, prefix, read, save_json, sha
from rollout_adapter import Adapter, check, delta
from rollout_layers import compare_states
from runtime import LINEARS
from smd import NativeSMDWeights, sigma_grids

# Each tuple is the precision of attention projections, MLPs and attention math.
# Last two isolate projection families while keeping the serving VC kernel.
ARMS = (
    ("fp4", "fp4", "vc"),
    ("fp4", "fp4", "bf16"),
    ("bf16", "bf16", "bf16"),
    ("bf16", "bf16", "vc"),
    ("bf16", "fp4", "vc"),
    ("fp4", "bf16", "vc"),
)


class StreamedLinear(torch.nn.Module):
    """Stream one released BF16 matrix at a time. Keep CPU storage between calls."""

    def __init__(self, source, key, original):
        super().__init__()
        self.source = source
        self.key = key
        self.shape = (original.out_features, original.in_features)
        self.host = None
        self.calls = 0
        assert original.bias is None and original.precision == "nvfp4"

    def forward(self, x):
        if self.host is None:
            self.host = self.source.projection(self.key)
        assert self.host.shape == self.shape and x.dtype == self.host.dtype == torch.bfloat16
        self.calls += 1
        return torch.nn.functional.linear(x, self.host.to(x.device, non_blocking=True))


@contextmanager
def precision(model, layers, arm):
    if arm not in ARMS:
        raise ValueError("Unexpected precision combination")
    qkv_out, mlp, backend = arm
    config = model.h3_attention_config
    previous = config["backend"]
    swaps = []
    try:
        config["backend"] = backend
        for j, block in enumerate(model.blocks):
            assert block.attn.h3_attention_config is config
            # The pipeline retains one attention object per head chunk.
            for chunk in block.attn.h3_head_attention_modules.values():
                assert chunk.h3_attention_config is config
            for name in LINEARS:
                family, leaf = name.split(".")
                if (mlp if family == "mlp" else qkv_out) == "bf16":
                    parent = getattr(block, family)
                    swaps.append((parent, leaf, getattr(parent, leaf)))
                    setattr(parent, leaf, layers[j, name])
        yield
    finally:
        for parent, leaf, old in reversed(swaps):
            setattr(parent, leaf, old)
        config["backend"] = previous


def relative(a, b):
    x, y = a.detach().cpu().float(), b.detach().cpu().float()
    return float((y - x).norm() / x.norm())


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy()).hexdigest()


def pair(model, run, original, edited):
    """Trace both trajectories. Exclude sequence padding in every measurement."""
    stored, stats, handles = {}, {}, []
    total = None
    first = True

    def record(key, x):
        n = len(x)
        x = x[: max(0, min(n, total - n * dist.get_rank()))]
        if first:
            assert key not in stored
            stored[key] = x.clone()
        else:
            stats[key] = compare_states(stored.pop(key), x)

    def before(module, args, kwargs):
        nonlocal total
        total = kwargs["transformer_options"]["h3_sp_tokens"]
        record("input", args[0])

    def pre(name):
        def capture(module, args):
            record(name, args[0])

        return capture

    def post(name):
        def capture(module, args, out):
            record(name, out)

        return capture

    handles.append(model.blocks[0].register_forward_pre_hook(before, with_kwargs=True))
    for i, b in enumerate(model.blocks, 1):
        if i <= 2:
            handles.extend(
                [
                    b.attn.qkv_proj.register_forward_pre_hook(pre(f"{i}.qkv_in")),
                    b.attn.qkv_proj.register_forward_hook(post(f"{i}.qkv_out")),
                    b.attn.out_proj.register_forward_pre_hook(pre(f"{i}.attended")),
                    b.attn.out_proj.register_forward_hook(post(f"{i}.out_proj")),
                    b.norm2.register_forward_pre_hook(pre(f"{i}.after_attention_residual")),
                ]
            )
        handles.append(b.register_forward_hook(post(str(i))))
    try:
        base = run(original)
        assert len(stored) == 61
        first = False
        live = run(edited)
        assert not stored and len(stats) == 61
    finally:
        for h in handles:
            h.remove()
    replay = run(original)
    assert len(base) == len(live) == len(replay) == 2
    assert all(torch.equal(a, b) for a, b in zip(base, replay, strict=True))
    packed = torch.stack(list(stats.values()))
    dist.all_reduce(packed)
    assert torch.isfinite(packed).all() and (packed[:, 1] > 0).all()
    return dict(
        tokens=total,
        exact_replay=True,
        video_velocity=relative(base[0], live[0]),
        audio_velocity=relative(base[1], live[1]),
        clean_sha256=[digest(t) for t in base],
        edited_sha256=[digest(t) for t in live],
        boundaries=list(stats),
        relative_l2=(packed[:, 0] / packed[:, 1]).sqrt().tolist(),
        changed_elements=packed[:, 2].long().tolist(),
        changed_tokens=packed[:, 3].long().tolist(),
    )


def verify_prior(row, previous):
    # The original trace contains only the input and the 50 block exits.
    keys = ["input"] + [str(k) for k in range(1, 51)]
    picks = [row["boundaries"].index(k) for k in keys]
    for key in ("changed_elements", "changed_tokens"):
        assert [row[key][i] for i in picks] == previous[key], key
    assert max(abs(row["relative_l2"][j] - previous["relative_l2"][i]) for i, j in enumerate(picks)) < 1e-7
    assert abs(row["video_velocity"] - previous["video_velocity"]) < 1e-7


@torch.inference_mode()
def diagnose(study, model, device):
    root = study.parents[1]
    old = root / "artifacts/rollout-loss"
    prior = read(old / "layers.json")
    selection = read(old / "training/selection.json")
    adapter = Adapter(old / f"training/head-{selection['best_trained_iteration']}.pt", device)
    assert adapter.digest == selection["sha256"] == prior["checkpoint"]
    assert dist.get_world_size() == 7 and len(model.blocks) == 50
    assert all(os.environ[f"H3_{key}_PACKET_PRECISION"] == "bf16" for key in ("QKV", "RETURN"))
    assert model.h3_attention_config["backend"] == "vc"
    cfg = read(old / "training/config.json")
    source = NativeSMDWeights(root / "models/smd8-t2va-fused/transformer")
    layers = {
        (j, n): StreamedLinear(source, f"blocks.{j}.{n}", block.get_submodule(n))
        for j, block in enumerate(model.blocks)
        for n in LINEARS
    }
    vg = sigma_grids(device)[0]
    data = load(os.environ["H3_CONDITIONING"])
    result = dict(
        steps=8,
        step=5,
        task="t2va",
        sp=7,
        packets="bf16",
        scale=0.0001,
        checkpoint=adapter.digest,
        manifest=cfg["base_sha256"],
        native_index=sha(source.root / "diffusion_pytorch_model.safetensors.index.json"),
        conditioning=sha(os.environ["H3_CONDITIONING"]),
        prior=sha(old / "layers.json"),
        inputs=[],
        rows=[],
    )
    for i in VALID:
        path = prefix(root, 0, i)
        assert sha(path) == cfg["traces"][str(i)]
        t, u = load(path)["steps"][3:5]
        v, x = t["velocity"].to(device), t["video"].to(device)
        dv = delta(x, v, vg[3], 3, adapter.weights)
        original = u["video"].to(device)
        dt = float(vg[4] - vg[3])
        edited = torch.add(x, v + result["scale"] * dv, alpha=dt)
        assert torch.equal(torch.add(x, v, alpha=dt), original) and not torch.equal(original, edited)
        audio = u["audio"].to(device)
        context = model.preprocess_text_embeds(data[i]["context"].to(device, torch.bfloat16))
        tags = data[i]["tags"].to(device)
        previous = next(r for r in prior["rows"] if r["index"] == i and r["packets"] == "bf16")
        changes = int(torch.count_nonzero(edited - original))
        assert changes == previous["input_changes"]

        def fingerprint():
            return [digest(z) for z in (original, edited, audio, context, tags)]

        hashes = fingerprint()
        result["inputs"].append(
            dict(
                index=i,
                seed=6100 + i,
                trace=cfg["traces"][str(i)],
                input_changes=changes,
                relative_l2=relative(original, edited),
                original=hashes[0],
                edited=hashes[1],
                audio=hashes[2],
                context=hashes[3],
                tags=hashes[4],
            )
        )

        def run(z):
            return model(
                [z, audio],
                vg[4:5] * 1000,
                context,
                transformer_options={"sample_sigmas": vg, "h3_step": 4, "h3_steps": 8},
                minimax_payload=dict(text_token_tags=tags),
            )

        for arm in ARMS:
            calls = {k: layer.calls for k, layer in layers.items()}
            with precision(model, layers, arm):
                row = pair(model, run, original, edited)
            assert fingerprint() == hashes
            for k, layer in layers.items():
                selected = arm[int(k[1].startswith("mlp."))] == "bf16"
                assert layer.calls - calls[k] == (3 if selected else 0)
            row.update(index=i, attention_projections=arm[0], mlp=arm[1], attention=arm[2])
            if arm == ARMS[0]:
                verify_prior(row, previous)
                row["prior_matched"] = True
            result["rows"].append(row)
            if dist.get_rank() == 0:
                print("PRECISION", i, *arm, row["video_velocity"], row["audio_velocity"], flush=True)
                save_json(study / "partial.json", result)
            dist.barrier()
    if dist.get_rank() == 0:
        save_json(study / "precision.json", result)


def main():
    import benchmark_layout as layout

    original = layout.sample

    def sample(model, condition, *args, **kw):
        check(condition, kw, model)
        if "limit_steps" not in kw:
            assert kw["seed"] == 6100
            diagnose(Path(os.environ["H3_STEP5_PRECISION"]), model, kw["devices"][0])
        return original(model, condition, *args, **kw)

    layout.sample = sample
    layout.main()


if __name__ == "__main__":
    main()
