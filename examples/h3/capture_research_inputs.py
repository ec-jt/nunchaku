"""Untimed full-resolution H3 captures for DeltaQuant, VC and training diagnostics."""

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
    args = p.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "ComfyUI"))
    import attention
    from runtime import load_model, sample

    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        [device],
        str(root / "models/h3-svdq-fp4-r32"),
        (),
        str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
        str(root / "models/pdd/time_embedder.safetensors"),
        svdq_dir=str(root / "models/h3-pdd-full-svdq-r32"),
    )
    attention.enable_fast_attention(model, "sol")
    conditions = torch.load(root / "artifacts/conditioning.pt", weights_only=True)
    current = {}
    original = attention.attention_kernel
    selected = {id(model.blocks[i].attn): i for i in [0, 36]}

    def capture_attention(module, q, k, v, options):
        if id(module) in selected and options["h3_step"] in [0, 7]:
            index, step, block = current["index"], options["h3_step"], selected[id(module)]
            layout = options["minimax_h3_layout"]
            geometry = dict(signature=list(layout.signature), segments=list(layout.segments))
            current["geometry"] = geometry
            path = output / f"attention-p{index}-s{step}-b{block}.pt"
            torch.save(
                dict(
                    q=q[:, :7].cpu(),
                    k=k[:, :7].cpu(),
                    v=v[:, :7].cpu(),
                    prompt_index=index,
                    step=step,
                    block=block,
                    geometry=geometry,
                    trajectory="calibrated_fp4_sol_sp1",
                    split="calibration" if index == 0 else "heldout",
                ),
                path,
            )
            print(json.dumps({"saved": str(path)}), flush=True)
        return original(module, q, k, v, options)

    attention.attention_kernel = capture_attention
    handles = []
    for block in [0, 36]:

        def hook(module, inputs, block=block):
            if current["step"] not in [0, 7]:
                return
            path = output / f'linear-p{current["index"]}-s{current["step"]}-b{block}.pt'
            torch.save(
                dict(
                    x=inputs[0].cpu(),
                    name=f"blocks.{block}.attn.qkv_proj",
                    index=current["index"],
                    step=current["step"],
                    split="calibration" if current["index"] == 0 else "heldout",
                ),
                path,
            )

        handles.append(model.blocks[block].attn.qkv_proj.register_forward_pre_hook(hook))
    for index in [0, 3]:
        current["index"] = index
        result = sample(
            model,
            conditions[index],
            1344,
            768,
            124,
            8,
            1000 + index,
            [device],
            callback=lambda step: current.update(step=step),
        )
        (output / f"geometry-p{index}.json").write_text(json.dumps(current["geometry"], indent=2))
        torch.save(result, output / f"sample-{index}.pt")
    for h in handles:
        h.remove()
    attention.attention_kernel = original


if __name__ == "__main__":
    main()
