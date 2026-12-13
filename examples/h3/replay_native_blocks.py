"""Compare port operators on identical native inputs, without trajectory drift."""

import argparse
import gc
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from pdd_arithmetic import SeparatePDDLinear
from runtime import load_model


def native_gate(x, gate, other, segments):
    for start, stop, row in segments:
        x[start:stop].add_(other[start:stop] * gate[row].to(x.dtype))
    return x


def native_norm(self, x):
    return F.rms_norm(x, (self.weight.numel(),), self.weight, self.eps)


def native_attention(self, x, rope_freqs=None, transformer_options=None):
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

    projection = self.qkv_proj
    assert isinstance(projection, SeparatePDDLinear)
    parts = []
    for weight, down, up in zip(projection.weight.chunk(3), projection.down, projection.up):
        parts.append(F.linear(x, weight) + F.linear(F.linear(x, down), up))
    packed = projection(x).chunk(3, dim=-1)
    self.replay_projection_comparison = [
        {"exact": torch.equal(a, b), "relative_l2": float((a.float() - b.float()).norm() / a.float().norm())}
        for a, b in zip(parts, packed)
    ]
    del packed
    q, k, v = [p.reshape(1, x.shape[0], self.heads, self.head_dim) for p in parts]
    q, k = native_norm(self.q_norm, q), native_norm(self.k_norm, k)
    # Keep the native FP32 cos/sin until the reference rotary operator casts them.
    q, k = [_apply_rotary_emb(p, *self.replay_native_rope) for p in (q, k)]
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return self.out_proj(y.transpose(1, 2).reshape(x.shape[0], -1))


def error(actual, expected):
    # Chunked CPU float64 reductions avoid retaining a second full block trace.
    numerator = denominator = maximum = 0.0
    equal = True
    for a, b in zip(actual.reshape(-1).split(1 << 20), expected.reshape(-1).split(1 << 20)):
        delta = a.double() - b.double()
        numerator += float(delta.square().sum())
        denominator += float(b.double().square().sum())
        maximum = max(maximum, float(delta.abs().max()))
        equal = equal and torch.equal(a, b)
    return {"relative_l2": (numerator / denominator) ** 0.5, "max_abs": maximum, "exact": equal}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms", default="current,exact,separate,both")
    args = parser.parse_args()
    root = Path(args.root)
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.ldm.minimax.model as port

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    traces = sorted(Path(args.capture).glob("*-b*.pt"))
    assert len(traces) == 6
    rows = []
    original_gate = port._mod_gate
    model = None
    arms = args.arms.split(",")
    assert all(arm in ("current", "exact", "separate", "both") for arm in arms)
    for arm in arms:
        if model is None or arm in ("current", "separate"):
            model = load_model(
                str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
                [torch.device("cpu")],
                pdd_adapter=str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
                pdd_time_embedder=str(root / "models/pdd/time_embedder.safetensors"),
                pdd_adapter_mode="separate" if arm in ("separate", "both") else "merge",
            )
        if arm in ("exact", "both"):
            from exact_adaln import apply_exact_adaln

            apply_exact_adaln(model, str(root / "models/h3-exact-adaln-pdd8"))
        model.adaln_t_table = model.adaln_t_table.cuda()
        if hasattr(model, "pdd_time_embedder"):
            model.pdd_time_embedder.cuda()
        for path in traces:
            trace = torch.load(path, weights_only=True)
            block = model.blocks[trace["block"]].cuda()
            hidden = trace["hidden_states"].squeeze(0).cuda()
            expected = trace["output"].squeeze(0)
            indices = trace["adaln_indices"].flatten()
            runs, counts = torch.unique_consecutive(indices, return_counts=True)
            offset, segments = 0, []
            for value, count in zip(runs.tolist(), counts.tolist()):
                segments.append((offset, offset + count, value))
                offset += count
            assert offset == hidden.shape[0]
            cos, sin = [r.cuda() for r in trace["rope"]]
            half = cos.shape[-1] // 2
            c, s = cos[:, :half], sin[:, :half]
            rope = torch.stack((c, -s, s, c), -1).reshape(1, hidden.shape[0], 1, half, 2, 2).to(hidden.dtype)
            temb = model._time_embedding(trace["times"].tolist(), hidden.device, hidden.dtype)
            variants = (
                ("port", "native-gate", "native-gate-norm", "native-gate-norm-attention")
                if arm == "both"
                else ("port",)
            )
            old_norms = [block.norm1.forward, block.norm2.forward]
            old_attn = block.attn.forward
            for variant in variants:
                port._mod_gate = original_gate if variant == "port" else native_gate
                if "norm" in variant:
                    for norm in (block.norm1, block.norm2):
                        norm.forward = types.MethodType(native_norm, norm)
                if "attention" in variant:
                    block.attn.forward = types.MethodType(native_attention, block.attn)
                    block.attn.replay_native_rope = (cos, sin)
                actual = block(hidden.clone(), temb, segments, rope).cpu()
                row = {
                    "arm": arm,
                    "variant": variant,
                    "step": trace["step"],
                    "block": trace["block"],
                    **error(actual, expected),
                }
                if "attention" in variant:
                    row["qkv_packing_comparison"] = block.attn.replay_projection_comparison
                rows.append(row)
                print(json.dumps(row), flush=True)
                del actual
            port._mod_gate = original_gate
            block.norm1.forward, block.norm2.forward = old_norms
            block.attn.forward = old_attn
            if hasattr(block.attn, "replay_native_rope"):
                del block.attn.replay_native_rope
            block.cpu()
            del trace, hidden, expected, temb, rope, cos, sin, c, s
            torch.cuda.empty_cache()
        if arm in ("exact", "both"):
            del model, block
            model = None
            gc.collect()
            torch.cuda.empty_cache()
    Path(args.output).write_text(
        json.dumps(
            {"scope": "Matched native block inputs, watch scene, steps 0/7; not a quality score", "rows": rows},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
