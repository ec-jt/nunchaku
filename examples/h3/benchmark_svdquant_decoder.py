"""Matched resident decoder timing using identical held-out latents."""

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

import torch
from profile_components import timed


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--video-vae", required=True)
    p.add_argument("--svdq-decoder", required=True)
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    sys.path.insert(0, args.comfy)
    import comfy.model_management as management
    import comfy.sd
    import comfy.utils
    from calibrated_runtime import DecoderLinear, apply_calibrated_decoder

    torch.set_num_threads(8)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for precision in ("fp16", "svdquant_fp4"):
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.video_vae))
        if precision == "svdquant_fp4":
            apply_calibrated_decoder(vae, args.svdq_decoder)
        for sample_path in args.samples:
            sample = torch.load(sample_path, weights_only=True)
            calls, layer_calls = [], {}
            handles = []
            for name, layer in vae.first_stage_model.named_modules():
                if isinstance(layer, DecoderLinear):

                    def hook(module, inputs, output, name=name):
                        layer_calls[name] = layer_calls.get(name, 0) + 1

                    handles.append(layer.register_forward_hook(hook))
            # Untimed warmup also verifies every quantized module is used.
            frames = vae.decode(sample["video"])
            for handle in handles:
                handle.remove()
            if precision == "svdquant_fp4" and (len(layer_calls) != 144 or min(layer_calls.values()) < 1):
                raise RuntimeError("Not all calibrated decoder modules executed")
            del frames
            for repeat in range(3):
                torch.cuda.reset_peak_memory_stats()
                frames, seconds = timed(lambda model=vae, latent=sample["video"]: model.decode(latent))
                if not torch.isfinite(frames).all():
                    raise RuntimeError("Non-finite decoded video")
                calls.append(dict(seconds=seconds, peak_memory_bytes=torch.cuda.max_memory_allocated()))
                if repeat < 2:
                    del frames
            if frames.ndim == 5:
                frames = frames.flatten(0, 1)
            pixels = (frames[: sample["frames"]].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            torch.save(pixels, output / f"{precision}-seed-{sample['seed']}.pt")
            record = dict(
                precision=precision,
                sample=sample_path,
                seed=sample["seed"],
                calls=calls,
                median_seconds=statistics.median(x["seconds"] for x in calls),
                layer_calls=layer_calls,
            )
            records.append(record)
            print(json.dumps(record), flush=True)
            del frames, pixels, sample
        management.unload_all_models()
        del vae
        gc.collect()
        torch.cuda.empty_cache()
    (output / "decoder-benchmark.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
