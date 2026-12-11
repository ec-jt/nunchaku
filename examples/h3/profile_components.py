"""Measure and trace text/VAE stages, separating load, cold and warm calls."""

import argparse
import gc
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch
from profile_layout import annotate, nvtx


def timed(call):
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - started


def export_mp4(frames, audio, rate, path):
    import av

    playback = (audio / max(1.0, audio.std().item() * 5)).clamp(-1, 1)
    with av.open(str(path), "w") as container:
        vs = container.add_stream("libx264", rate=24)
        vs.width, vs.height, vs.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        vs.options = {"crf": "18", "preset": "fast"}
        aus = container.add_stream("aac", rate=rate)
        aus.layout = "stereo"
        for index, array in enumerate(frames.numpy()):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 24)
            for packet in vs.encode(frame):
                container.mux(packet)
        for packet in vs.encode():
            container.mux(packet)
        for position in range(0, playback.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                playback[:, position : position + 1024].numpy().copy(), format="fltp", layout="stereo"
            )
            frame.sample_rate = rate
            frame.pts, frame.time_base = position, Fraction(1, rate)
            for packet in aus.encode(frame):
                container.mux(packet)
        for packet in aus.encode():
            container.mux(packet)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--component", choices=["text", "video", "audio"], required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--video-vae", required=True)
    p.add_argument("--audio-vae", required=True)
    args = p.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.model_management as management
    import comfy.sd
    import comfy.utils

    torch.set_num_threads(8)
    torch.cuda.set_device(0)
    sample = torch.load(args.sample, weights_only=True)
    records = {"component": args.component, "calls": [], "sample": args.sample}
    if args.component == "text":
        model, load_seconds = timed(
            lambda: comfy.sd.load_clip(
                [args.encoder],
                clip_type=comfy.sd.CLIPType.MINIMAX,
                model_options={"load_device": torch.device("cuda:0"), "offload_device": torch.device("cpu")},
            )
        )
        network = model.cond_stage_model

        def call():
            return model.encode_from_tokens_scheduled(model.tokenize(sample["prompt"]))[0][0]

    else:
        path = args.video_vae if args.component == "video" else args.audio_vae
        model, load_seconds = timed(lambda: comfy.sd.VAE(sd=comfy.utils.load_torch_file(path)))
        network = model.first_stage_model
        records["output_device"] = str(model.output_device)

        def call():
            return model.decode(sample[args.component])

    records["model_load_seconds"] = load_seconds
    for repeat in range(4):
        capture = repeat == 3
        restores = []
        if capture:
            for name, module in network.named_modules():
                annotate(module, "forward", f"module:{name or 'root'}:{type(module).__name__}", restores)
            if hasattr(network, "decode"):
                annotate(network, "decode", "vae:decode", restores)
            annotate(management, "load_models_gpu", "model:ensure_resident", restores)
            torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.reset_peak_memory_stats()
        with nvtx(f"stage:{args.component}:{repeat}"):
            result, seconds = timed(call)
        if capture:
            torch.cuda.cudart().cudaProfilerStop()
        for owner, name, original in reversed(restores):
            setattr(owner, name, original)
        records["calls"].append(
            {
                "repeat": repeat,
                "captured": capture,
                "seconds": seconds,
                "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                "shape": list(result.shape),
            }
        )
        if not torch.isfinite(result).all():
            raise RuntimeError("Non-finite component output")
        print(json.dumps(records["calls"][-1]), flush=True)
        if repeat < 3:
            del result
    if args.component == "video":

        def postprocess():
            frames = result.flatten(0, 1) if result.ndim == 5 else result
            return (frames[: sample["frames"]].clamp(0, 1) * 255).round().to(torch.uint8).cpu()

        frames, records["video_postprocess_seconds"] = timed(postprocess)
        del result, model, network
        management.unload_all_models()
        gc.collect()
        audio_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.audio_vae))
        audio = audio_vae.decode(sample["audio"]).movedim(-1, 1)[0].float().cpu()
        rate = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 32000))
        _, records["mp4_export_seconds"] = timed(lambda: export_mp4(frames, audio, rate, output / "profile-video.mp4"))
    (output / f"{args.component}.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(records), flush=True)


if __name__ == "__main__":
    main()
