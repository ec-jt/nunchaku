"""Matched native block inputs, fused equivalence and independent QK normalization check."""

import argparse
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from native_arithmetic import attention_forward, block_forward
from replay_native_blocks import error, native_attention
from runtime import load_model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy_kitchen as ck

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        [torch.device("cpu")],
        pdd_adapter=str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
        pdd_time_embedder=str(root / "models/pdd/time_embedder.safetensors"),
        pdd_adapter_mode="separate",
        exact_adaln_path=str(root / "models/h3-exact-adaln-pdd8"),
    )
    rows, qk_rows = [], []
    for path in sorted((root / "artifacts/native-parity/native-trace/captures").glob("*-b*.pt")):
        trace = torch.load(path, weights_only=True)
        block = model.blocks[trace["block"]].cuda()
        hidden, expected = trace["hidden_states"][0].cuda(), trace["output"][0]
        runs, counts = torch.unique_consecutive(trace["adaln_indices"].flatten(), return_counts=True)
        offset, segments = 0, []
        for value, count in zip(runs.tolist(), counts.tolist()):
            segments.append((offset, offset + count, value))
            offset += count
        co, si = [r.cuda() for r in trace["rope"]]
        c, s = co[:, :48], si[:, :48]
        rope = torch.stack((c, -s, s, c), -1).reshape(1, hidden.shape[0], 1, 48, 2, 2).bfloat16()
        temb = model._time_embedding(trace["times"].tolist(), hidden.device, hidden.dtype)
        original_block, original_attention = block.forward, block.attn.forward
        captured = []

        def capture(module, inputs):
            if not captured:
                captured.append(inputs[0][:4096].detach().clone())

        hook = block.attn.register_forward_pre_hook(capture)
        both = None
        for mode, implementation in (
            ("port", "torch"),
            ("residual", "torch"),
            ("qk", "torch"),
            ("both", "torch"),
            ("both", "fused"),
            ("native-sdpa", "fused"),
        ):
            config = {"mode": mode, "implementation": implementation, "qk": mode in ("qk", "both", "native-sdpa")}
            block.h3_arithmetic_config = block.attn.h3_arithmetic_config = config
            block.forward = (
                types.MethodType(block_forward, block)
                if mode in ("residual", "both", "native-sdpa")
                else original_block
            )
            block.attn.forward = types.MethodType(attention_forward, block.attn) if config["qk"] else original_attention
            if mode == "native-sdpa":
                block.attn.replay_native_rope = (co, si)
                block.attn.forward = types.MethodType(native_attention, block.attn)
            actual = block(hidden.clone(), temb, segments, rope).cpu()
            if mode == "both" and implementation == "torch":
                both = actual
            row = {
                "step": trace["step"],
                "block": trace["block"],
                "mode": mode,
                "implementation": implementation,
                **error(actual, expected),
            }
            if mode == "both" and implementation == "fused":
                row["native_torch_exact"] = torch.equal(actual, both)
                assert row["native_torch_exact"], row
            rows.append(row)
            print(json.dumps(row), flush=True)
        hook.remove()
        qkv = block.attn.qkv_proj(captured[0]).reshape(-1, 3, block.attn.heads, 128)
        identity = torch.zeros(1, len(qkv), 1, 48, 2, 2, device="cuda", dtype=torch.bfloat16)
        identity[..., 0, 0] = identity[..., 1, 1] = 1
        port = qkv.clone()
        ck.rms_rope_split_half_(
            port[:, 0][None],
            port[:, 1][None],
            identity,
            block.attn.q_norm.weight,
            block.attn.k_norm.weight,
            epsilon=block.attn.q_norm.eps,
            rot_dim=96,
        )
        for axis, norm in ((0, block.attn.q_norm), (1, block.attn.k_norm)):
            native = F.rms_norm(qkv[:, axis], (128,), norm.weight, norm.eps)
            qk_rows.append(
                {
                    "step": trace["step"],
                    "block": trace["block"],
                    "axis": axis,
                    **error(port[:, axis].cpu(), native.cpu()),
                }
            )
        block.forward, block.attn.forward = original_block, original_attention
        if hasattr(block.attn, "replay_native_rope"):
            del block.attn.replay_native_rope
        block.cpu()
        captured.clear()
        del hidden, expected, trace, co, si, rope, temb, actual, both, qkv, port, native
        torch.cuda.empty_cache()
        args.output.write_text(json.dumps({"blocks": rows, "qk_normalization": qk_rows}, indent=2) + "\n")
    assert len(rows) == 36 and len(qk_rows) == 12


if __name__ == "__main__":
    main()
