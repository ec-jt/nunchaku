"""Capture all heads from the paper-sized eight-step PDD trajectory."""

import argparse
import json
import sys
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--frames", type=int, default=243)
    a = p.parse_args()
    root = Path(a.root)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "ComfyUI"))
    import attention
    from runtime import load_model, sample

    torch.set_num_threads(1)
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        [torch.device("cuda:0")],
        str(root / "models/h3-svdq-fp4-r32"),
        (),
        str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
        str(root / "models/pdd/time_embedder.safetensors"),
        svdq_dir=str(root / "models/h3-pdd-full-svdq-r32"),
    )
    attention.enable_fast_attention(model, "sol")
    original = attention.attention_kernel

    def capture(module, q, k, v, options):
        step = options["h3_step"]
        if module is model.blocks[0].attn and step in [0, 7]:
            layout = options["minimax_h3_layout"]
            path = output / f"attention-p3-s{step}-b0.pt"
            torch.save(
                dict(
                    q=q.cpu(),
                    k=k.cpu(),
                    v=v.cpu(),
                    prompt_index=3,
                    step=step,
                    block=0,
                    geometry=dict(signature=list(layout.signature), segments=list(layout.segments)),
                    trajectory="calibrated_fp4_stable_sol_sp1",
                    split="heldout",
                    frames=a.frames,
                ),
                path,
            )
            print(json.dumps(dict(saved=str(path), shape=list(q.shape))), flush=True)
        return original(module, q, k, v, options)

    attention.attention_kernel = capture
    condition = torch.load(root / "artifacts/conditioning.pt", weights_only=True)[3]
    result = sample(model, condition, 1344, 768, a.frames, 8, 1003, [torch.device("cuda:0")])
    torch.save(result, output / "sample-3.pt")


if __name__ == "__main__":
    main()
