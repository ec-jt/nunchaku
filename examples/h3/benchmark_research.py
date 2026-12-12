"""Matched real-H3 operator diagnostics; no claim of full-model distillation."""

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


def measure(fn, repeats=9):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return dict(median_ms=statistics.median(times), samples_ms=times), out


def error(out, ref):
    difference = out.float() - ref.float()
    return dict(
        relative_rmse=float(difference.norm() / ref.float().norm().clamp_min(1e-20)),
        rmse=float(difference.square().mean().sqrt()),
        finite=bool(torch.isfinite(out).all()),
    )


def teacher(root, name):
    from convert_fp6 import pdd_factors

    adapter_path = root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"
    with safe_open(str(adapter_path), framework="pt") as f:
        metadata = f.metadata()
    adapter = load_file(str(adapter_path))
    parts = name.split(".", 2)
    down, up = pdd_factors(adapter, int(parts[1]), parts[2], float(metadata["lora_alpha"]) / int(metadata["lora_rank"]))
    with safe_open(str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"), framework="pt") as f:
        weight = f.get_tensor(name + ".weight").cuda()
        bias = f.get_tensor(name + ".bias").cuda() if name + ".bias" in f.keys() else None
    weight = (weight.float() + up.cuda().float() @ down.cuda().float()).to(weight.dtype)
    return weight, bias


@torch.no_grad()
def attention_bench(root, captures, emit):
    import comfy_kitchen as ck
    from sageattn3 import sageattn3_blackwell
    from vc_attention import vc_attention, video_permutation

    for path in sorted(captures.glob("attention-*.pt")):
        data = torch.load(path, weights_only=True)
        q, k, v = [data[key].cuda().transpose(0, 1).unsqueeze(0).contiguous() for key in ("q", "k", "v")]
        start, stop = next((a, b) for a, b, kind in data["geometry"]["segments"] if kind == "video")
        # Sample queries, but retain ALL keys/values in the BF16 accuracy reference.
        qi = torch.linspace(0, q.shape[2] - 1, 257, device="cuda").round().long()
        ref = F.scaled_dot_product_attention(q[:, :, qi], k, v)
        perm_time, order = measure(lambda: video_permutation(v, start, stop), repeats=3)
        emit(dict(kind="vc_grouping", capture=path.name, **perm_time))
        variants = {
            "int8": lambda: ck.int8_attention(q, k, v),
            "sage3": lambda: sageattn3_blackwell(q, k.clone(), v, is_causal=False),
            "vc_expcast": lambda: vc_attention(q, k, v, smooth=False),
            "vc_mean": lambda: vc_attention(q, k, v, smooth=True),
            "vc_grouped": lambda: vc_attention(q, k, v, smooth=True, permutation=order),
            "vc_native_expcast": lambda: vc_attention(q, k, v, smooth=False, native_preprocess=True),
            "vc_native_grouped": lambda: vc_attention(q, k, v, smooth=True, permutation=order, native_preprocess=True),
            "sol": lambda: ck.sol_attn(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                tau=1.0,
                sink_blocks=[0, (start + 63) // 64],
                sink_q=[0, (start + 63) // 64],
                tail=True,
            ).transpose(1, 2),
        }
        for name, fn in variants.items():
            timing, out = measure(fn)
            emit(
                dict(
                    kind="attention",
                    capture=path.name,
                    variant=name,
                    shape=list(q.shape),
                    accuracy_queries=257,
                    **timing,
                    **error(out[:, :, qi], ref),
                )
            )
        q = k = v = out = ref = order = None
        gc.collect()
        torch.cuda.empty_cache()


def linear_bench(root, captures, emit, output):
    from calibrated_runtime import read_layer

    from nunchaku.models.fourtune import FourTuneLinear
    from nunchaku.quantization.deltaquant import DeltaQuantLinear

    directory = root / "models/h3-pdd-full-svdq-r32"
    manifest = json.loads((directory / "manifest.json").read_text())
    for block in [0, 36]:
        name = f"blocks.{block}.attn.qkv_proj"
        base = read_layer(directory, name, manifest["layers"][name]).cuda()
        w, bias = teacher(root, name)
        delta = DeltaQuantLinear(base)
        candidates = {
            kind: DeltaQuantLinear(base, core_arithmetic=kind, native_prepare=True)
            for kind in ("bf16", "fp8", "fp6", "fp4")
        }
        for prompt in [0, 3]:
            geometry = json.loads((captures / f"geometry-p{prompt}.json").read_text())
            sig = geometry["signature"]
            shape = (sig[1], sig[2] // 2, sig[3] // 2)
            video_start = next(a for a, b, kind in geometry["segments"] if kind == "video")
            for step in [0, 7]:
                path = captures / f"linear-p{prompt}-s{step}-b{block}.pt"
                x = torch.load(path, weights_only=True)["x"].cuda()
                rows = torch.linspace(0, x.shape[0] - 1, 2048, device="cuda").round().long()
                with torch.no_grad():
                    ref = F.linear(x[rows], w, bias)
                    for variant, fn in [
                        ("calibrated_fp4", lambda: base(x)),
                        ("delta_fp8_core", lambda: delta(x, video_start=video_start, geometry=shape, step=step)),
                        *[
                            (
                                "delta_native_" + kind,
                                lambda candidate=candidate: candidate(
                                    x, video_start=video_start, geometry=shape, step=step
                                ),
                            )
                            for kind, candidate in candidates.items()
                        ],
                    ]:
                        timing, out = measure(fn, repeats=5)
                        emit(dict(kind="linear", capture=path.name, variant=variant, **timing, **error(out[rows], ref)))
                x = out = ref = None
        delta = candidates = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(900 + block)
        layer = FourTuneLinear(base, rank=64)
        train = []
        heldout = []
        for prompt, target in [(0, train), (3, heldout)]:
            for step in [0, 7]:
                x = torch.load(captures / f"linear-p{prompt}-s{step}-b{block}.pt", weights_only=True)["x"]
                # Fixed disjoint prompts; sample uniformly over every modality/token range.
                rows = torch.linspace(0, x.shape[0] - 1, 4096).round().long()
                selected = x[rows].cuda()
                with torch.no_grad():
                    y = F.linear(selected, w, bias)
                target.append((selected, y))

        def evaluate():
            with torch.no_grad():
                return [dict(step=step, **error(layer(x), y)) for step, (x, y) in zip([0, 7], heldout)]

        before = evaluate()
        optimizer = torch.optim.AdamW([layer.lora_down, layer.lora_up], lr=2e-4, weight_decay=0)
        losses = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for iteration in range(128):
            x, y = train[iteration % len(train)]
            ids = torch.randperm(x.shape[0], device="cuda")[:512]
            inputs = x[ids].detach().requires_grad_(True)
            optimizer.zero_grad(set_to_none=True)
            prediction = layer(inputs)
            loss = (prediction.float() - y[ids].float()).square().mean() / y[ids].float().square().mean().clamp_min(
                1e-12
            )
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(inputs.grad).all():
                raise RuntimeError("Non-finite H3 training loss/input gradient")
            torch.nn.utils.clip_grad_norm_([layer.lora_down, layer.lora_up], 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        after = evaluate()
        torch.save(
            dict(
                state=layer.cpu().state_dict(),
                name=name,
                rank=64,
                train_prompt=0,
                heldout_prompt=3,
                purpose="layerwise_quantization_recovery_only_not_step_distillation",
            ),
            output / f"fourtune-b{block}.pt",
        )
        emit(
            dict(
                kind="fourtune_training",
                layer=name,
                iterations=128,
                seconds=seconds,
                losses=losses,
                heldout_before=before,
                heldout_after=after,
                calls=layer.calls,
                scope="layerwise quantization recovery, not a distilled H3 checkpoint",
            )
        )
        layer = base = w = bias = train = heldout = optimizer = None
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--kind", choices=["attention", "linear"], required=True)
    args = p.parse_args()
    root = Path(args.root)
    output = root / "artifacts/delta-fourtune-vc"
    sys.path.insert(0, str(root / "ComfyUI"))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False

    def emit(record):
        with (output / f"{args.kind}-operators.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    if args.kind == "attention":
        attention_bench(root, output / "captures", emit)
    else:
        linear_bench(root, output / "captures", emit, output)


if __name__ == "__main__":
    main()
