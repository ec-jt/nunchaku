"""Capture calibration-only PDD trajectories and decoder inputs at target resolution."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch
from runtime import LINEARS, load_model, sample


def selected_rows(length, count, device):
    # Include the sequence boundaries and uniform coverage of the full sequence.
    return torch.linspace(0, length - 1, count, device=device).round().long()


class Capture:
    def __init__(self, directory, rows):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rows = rows
        self.data = {}
        self.current = {}
        self.ropes = {}

    def add(self, name, x, **metadata):
        original = x.detach()
        x = original.reshape(-1, original.shape[-1])
        sequence = original.reshape(-1, original.shape[-2], original.shape[-1])[0]
        ids = selected_rows(sequence.shape[0], self.rows, x.device)
        maximum = x.abs().amax(0).float().cpu()
        state = self.data.setdefault(name, {"inputs": [], "records": [], "activation_max": maximum})
        state["activation_max"] = torch.maximum(state["activation_max"], maximum)
        state["inputs"].append(sequence[ids].unsqueeze(0).cpu())
        state["records"].append(dict(self.current, tokens=sequence.shape[0], batch_sample=0, **metadata))
        if name in self.ropes:
            rope = self.ropes[name]
            if rope.ndim == 6:
                rope = rope[:1]
            axis = next(i for i, size in enumerate(rope.shape) if size == sequence.shape[0])
            selected = rope.index_select(axis, ids).cpu()
            state.setdefault("rope", []).append(selected)

    def flush(self):
        for name, state in self.data.items():
            torch.save(state, self.directory / f"{name}.pt")
        print(json.dumps({"captured": str(self.directory), "layers": len(self.data)}), flush=True)


@contextlib.contextmanager
def decoder_capture(vae, collector):
    import comfy.ops

    targets = {
        id(module): name
        for name, module in vae.first_stage_model.named_modules()
        if name.startswith("decoder.transformer_blocks.")
        and name.endswith(("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"))
    }
    original = comfy.ops.linear_input_act
    counts = {}
    handles = []
    for name, block in vae.first_stage_model.named_modules():
        if name.startswith("decoder.transformer_blocks.") and name.count(".") == 2:

            def capture_rope(module, inputs, name=name):
                collector.ropes[name + ".attn.to_qkv"] = inputs[1]

            handles.append(block.register_forward_pre_hook(capture_rope))

    def run(linear, x, input_act, act_weight=None, act_eps=0.0, residual=None, residual_scale=None):
        if id(linear) in targets:
            name = targets[id(linear)]
            invocation = counts.get(name, 0)
            counts[name] = invocation + 1
            # Eight tiles spread across the stock 56 decoder calls, per prompt.
            if invocation in (0, 7, 15, 23, 31, 39, 47, 55):
                actual = comfy.ops._eager_input_act(x, input_act, act_weight, act_eps)
                collector.add(name, actual, tile=invocation)
        return original(linear, x, input_act, act_weight, act_eps, residual, residual_scale)

    comfy.ops.linear_input_act = run
    try:
        yield
    finally:
        comfy.ops.linear_input_act = original
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--conditioning", required=True)
    p.add_argument("--pdd-adapter")
    p.add_argument("--pdd-time-embedder")
    p.add_argument("--smd-root")
    p.add_argument("--exact-adaln-path")
    p.add_argument("--devices", default="0,1")
    p.add_argument("--video-vae", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--indices", default="0,1,2")
    p.add_argument("--stage", choices=["dit", "decoder"], required=True)
    args = p.parse_args()
    sys.path.insert(0, args.comfy)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    conditions = torch.load(args.conditioning, weights_only=True)
    indices = [int(i) for i in args.indices.split(",")]
    if any(conditions[i]["split"] != "calibration" for i in indices):
        raise ValueError("Held-out prompts must not enter calibration")
    collector = Capture(output / args.stage, args.rows)
    if args.stage == "dit":
        devices = [torch.device("cuda:" + i) for i in args.devices.split(",")]
        model = load_model(
            args.checkpoint,
            devices,
            pdd_adapter=args.pdd_adapter,
            pdd_time_embedder=args.pdd_time_embedder,
            smd_root=args.smd_root,
            exact_adaln_path=args.exact_adaln_path,
            arithmetic_mode="both" if args.smd_root else "port",
        )
        if args.smd_root:
            import types

            from attention import enable_fast_attention
            from motion_capacity_control import chunked_attention

            enable_fast_attention(model, "bf16")
            for block in model.blocks:
                block.attn.forward = types.MethodType(chunked_attention, block.attn)
        handles = []
        for i, block in enumerate(model.blocks):

            def capture_rope(module, inputs, i=i):
                collector.ropes[f"blocks.{i}.attn.qkv_proj"] = inputs[3]

            handles.append(block.register_forward_pre_hook(capture_rope))
            for name in LINEARS:
                key = f"blocks.{i}.{name}"

                def hook(module, inputs, key=key):
                    collector.add(key, inputs[0])

                handles.append(block.get_submodule(name).register_forward_pre_hook(hook))
        for index in indices:
            collector.current = {"prompt_index": index, "split": "calibration", "step": -1}
            result = sample(
                model,
                conditions[index],
                1344,
                768,
                124,
                8,
                1000 + index,
                devices,
                callback=lambda step: collector.current.update(step=step),
            )
            torch.save(result, output / f"sample-{index}.pt")
            collector.flush()
        for handle in handles:
            handle.remove()
    else:
        import comfy.sd
        import comfy.utils

        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.video_vae))
        for index in indices:
            collector.current = {"prompt_index": index, "split": "calibration"}
            result = torch.load(output / f"sample-{index}.pt", weights_only=True)
            with decoder_capture(vae, collector):
                frames = vae.decode(result["video"])
            if not torch.isfinite(frames).all():
                raise RuntimeError("Non-finite calibration decode")
            collector.flush()
            del frames
    manifest = dict(
        stage=args.stage,
        rows_per_call=args.rows,
        indices=indices,
        steps=8,
        width=1344,
        height=768,
        frames=124,
        model="BF16 with merged SMD adapter" if args.smd_root else "BF16 with merged PDD adapter",
        layers=len(collector.data),
        calls={k: len(v["inputs"]) for k, v in collector.data.items()},
    )
    (output / f"{args.stage}-manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
