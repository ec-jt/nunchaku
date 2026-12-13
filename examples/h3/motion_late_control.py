"""Replace only the last one/two denoiser evaluations on saved FP4 states.

VC remains active at all eight evaluations; these capacity runs are untimed
causal controls, not a serving configuration. No frames are used for fitting.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from motion_capacity_control import build_model
from runtime import sample, synchronize


def write_sample(result, directory, index):
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(result, directory / f"sample-{index}.pt")
    (directory / f"sample-{index}.json").write_text(
        json.dumps({k: v for k, v in result.items() if not isinstance(v, torch.Tensor)}, indent=2) + "\n"
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    devices = [torch.device("cuda", i) for i in range(2)]
    model = build_model(a.root, "fp4", devices)
    from comfy.ldm.minimax.model import time_shift_sigma

    conditions = torch.load(
        a.root / "artifacts/bf16-quality/original-conditioning.pt", map_location="cpu", weights_only=True
    )
    for index in (3, 4):

        def capture(module, args, kwargs):
            step = kwargs["transformer_options"]["h3_step"]
            if step in (6, 7):
                state = dict(video=args[0][0].cpu().clone(), audio=args[0][1].cpu().clone(), step=step, index=index)
                torch.save(state, a.output / f"state-{index}-{step}.pt")

        handle = model.register_forward_pre_hook(capture, with_kwargs=True)
        result = sample(model, conditions[index], 1344, 768, 124, 8, 1000 + index, devices)
        handle.remove()
        previous = torch.load(
            a.root / f"artifacts/motion-ghosting/capacity-fp4/latents/sample-{index}.pt", weights_only=True
        )
        result["baseline_exact"] = all(torch.equal(result[k], previous[k]) for k in ("video", "audio"))
        assert result["baseline_exact"], "Capture changed the FP4 trajectory"
        write_sample(result, a.output / "baseline", index)
    del model, previous, result
    gc.collect()
    for device in devices:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    model = build_model(a.root, "bf16", devices)
    base = torch.linspace(1, 0, 9, device=devices[0], dtype=torch.float32)
    vg, ag = time_shift_sigma(base, 1, 12), time_shift_sigma(base, 1, 3)
    for index in (3, 4):
        context = model.preprocess_text_embeds(conditions[index]["context"].to(devices[0], torch.bfloat16))
        payload = {"text_token_tags": conditions[index]["tags"].to(devices[0])}
        for start in (7, 6):
            state = torch.load(a.output / f"state-{index}-{start}.pt", map_location=devices[0], weights_only=True)
            video, audio = state["video"], state["audio"]
            synchronize(devices)
            began = time.perf_counter()
            for step in range(start, 8):
                out = model(
                    [video, audio],
                    vg[step : step + 1] * 1000,
                    context,
                    transformer_options={"sample_sigmas": vg, "h3_step": step, "h3_steps": 8},
                    minimax_payload=payload,
                )
                video.add_(out[0].float(), alpha=float(vg[step + 1] - vg[step]))
                audio.add_(out[1].float(), alpha=float(ag[step + 1] - ag[step]))
            synchronize(devices)
            result = torch.load(a.output / "baseline" / f"sample-{index}.pt", weights_only=True)
            result.update(
                video=video.cpu(),
                audio=audio.cpu(),
                denoise_seconds=None,
                progress=[],
                counterfactual_bf16_from_step=start,
                suffix_seconds=time.perf_counter() - began,
                timing_scope="Untimed capacity control; saved FP4 prefix, BF16 suffix, VC throughout",
            )
            write_sample(result, a.output / f"last-{8-start}-bf16", index)
            print(
                json.dumps(dict(index=index, bf16_evaluations=8 - start, seconds=result["suffix_seconds"])), flush=True
            )
    (a.output / "complete").touch()


if __name__ == "__main__":
    main()
