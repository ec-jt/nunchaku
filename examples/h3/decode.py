"""Decode H3 latents with identical VAEs and save reviewable AV artifacts."""

import argparse
import json
import sys
import time
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--video-vae", required=True)
    parser.add_argument("--audio-vae", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--svdq-decoder")
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    import comfy.model_management
    import comfy.sd
    import comfy.utils

    torch.set_num_threads(8)
    sample = torch.load(args.sample, weights_only=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    video_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.video_vae))
    if args.svdq_decoder:
        from calibrated_runtime import apply_calibrated_decoder

        apply_calibrated_decoder(video_vae, args.svdq_decoder)
    torch.cuda.synchronize()
    start = time.perf_counter()
    frames = video_vae.decode(sample["video"])
    if frames.ndim == 5:
        frames = frames.flatten(0, 1)
    if not torch.isfinite(frames).all():
        raise RuntimeError("Non-finite decoded video")
    frames = (frames[: sample["frames"]].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    torch.cuda.synchronize()
    video_seconds = time.perf_counter() - start
    comfy.model_management.unload_all_models()
    del video_vae
    audio_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.audio_vae))
    torch.cuda.synchronize()
    start = time.perf_counter()
    audio = audio_vae.decode(sample["audio"]).movedim(-1, 1)[0].float().cpu()
    sample_rate = getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 32000))
    torch.cuda.synchronize()
    audio_seconds = time.perf_counter() - start
    if not torch.isfinite(audio).all():
        raise RuntimeError("Non-finite decoded audio")
    gain_divisor = max(1.0, audio.std().item() * 5)
    playback = (audio / gain_divisor).clamp(-1, 1)
    torch.save({"video": frames, "audio": audio, "sample_rate": sample_rate}, output / "decoded.pt")
    with wave.open(str(output / "audio.wav"), "wb") as wav:
        wav.setnchannels(playback.shape[0])
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes((playback.T.numpy() * 32767).round().astype("<i2").tobytes())
    with av.open(str(output / "video.mp4"), "w") as container:
        video_stream = container.add_stream("libx264", rate=24)
        video_stream.width, video_stream.height = frames.shape[2], frames.shape[1]
        video_stream.pix_fmt = "yuv420p"
        video_stream.options = {"crf": "18", "preset": "fast"}
        audio_stream = container.add_stream("aac", rate=sample_rate)
        audio_stream.layout = "stereo"
        for i, array in enumerate(frames.numpy()):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, 24)
            for packet in video_stream.encode(frame):
                container.mux(packet)
        for packet in video_stream.encode():
            container.mux(packet)
        for position in range(0, playback.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                playback[:, position : position + 1024].numpy().copy(), format="fltp", layout="stereo"
            )
            frame.sample_rate = sample_rate
            frame.pts, frame.time_base = position, Fraction(1, sample_rate)
            for packet in audio_stream.encode(frame):
                container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
    thumb_w, thumb_h = 336, round(336 * frames.shape[1] / frames.shape[2])
    sheet = Image.new("RGB", (thumb_w * 3, (thumb_h + 24) * 2), "#202020")
    draw = ImageDraw.Draw(sheet)
    for i, index in enumerate(np.linspace(0, len(frames) - 1, 6).round().astype(int)):
        thumb = Image.fromarray(frames[index].numpy()).resize((thumb_w, thumb_h))
        x, y = (i % 3) * thumb_w, (i // 3) * (thumb_h + 24)
        sheet.paste(thumb, (x, y))
        draw.text((x + 6, y + thumb_h + 4), f"Frame {index}", fill="white")
    sheet.save(output / "contact-sheet.jpg", quality=95)
    metadata = {
        "video_decode_seconds": video_seconds,
        "audio_decode_seconds": audio_seconds,
        "video_shape": list(frames.shape),
        "audio_shape": list(audio.shape),
        "sample_rate": sample_rate,
        "audio_playback_gain_divisor": gain_divisor,
        "audio_raw_rms": audio.square().mean().sqrt().item(),
        "sample": args.sample,
    }
    (output / "decode.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
