"""Compare CPU x264 and GPU NVENC on identical pixels/audio, outside inference."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import av
import numpy as np
import torch
from nvenc_export import export_mp4 as nvenc
from profile_components import export_mp4 as x264


def inspect(path, reference):
    squared, count, timestamps, types = 0.0, 0, [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        metadata = dict(width=stream.width, height=stream.height, rate=str(stream.average_rate))
        for frame in container.decode(video=0):
            if count == 0:
                metadata.update(color_space=frame.colorspace, color_range=frame.color_range)
            pixels = frame.to_ndarray(format="rgb24")
            delta = pixels.astype(np.float32) - reference[count].numpy().astype(np.float32)
            squared += float(np.square(delta).sum(dtype=np.float64))
            timestamps.append(float(frame.pts * frame.time_base))
            types.append(str(frame.pict_type))
            count += 1
    assert count == len(reference)
    assert np.allclose(timestamps, np.arange(count) / 24, atol=1e-6)
    mse = squared / reference.numel()
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        audio = np.concatenate([frame.to_ndarray() for frame in container.decode(audio=0)], axis=1)
        metadata.update(audio_rate=stream.rate, audio_channels=stream.channels)
    assert metadata["audio_rate"] == 32000 and metadata["audio_channels"] == 2
    assert np.isfinite(audio).all()
    return (
        dict(
            **metadata,
            frames=count,
            timestamps_exact=True,
            rgb_psnr_db=10 * math.log10(255**2 / mse) if mse else None,
            bytes=path.stat().st_size,
            picture_types=sorted(set(types)),
            audio_samples=audio.shape[1],
            audio_finite=True,
        ),
        audio,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for index, sample_path in enumerate(args.samples):
        decoded = torch.load(sample_path, weights_only=True, map_location="cpu")
        frames, audio, rate = decoded["video"], decoded["audio"], decoded["sample_rate"]
        frames = frames.reshape(-1, *frames.shape[-3:])
        assert frames.dtype == torch.uint8
        # Match the decoder's planar storage and channels-last view.
        device_frames = frames.permute(0, 3, 1, 2).contiguous().cuda().permute(0, 2, 3, 1)
        torch.cuda.synchronize()
        records, decoded_audio = {}, {}
        for backend in ("libx264", "nvenc"):
            times = []
            for repeat in range(3):
                path = output / f"sample-{index}-{backend}.mp4"
                if args.profile and backend == "nvenc" and repeat == 2:
                    torch.cuda.cudart().cudaProfilerStart()
                    torch.cuda.nvtx.range_push("export:gpu_nvenc")
                started = time.perf_counter()
                details = (
                    nvenc(device_frames, audio, rate, path) if backend == "nvenc" else x264(frames, audio, rate, path)
                )
                elapsed = time.perf_counter() - started
                if args.profile and backend == "nvenc" and repeat == 2:
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.cudart().cudaProfilerStop()
                if repeat:
                    times.append(elapsed)
            quality, decoded_audio[backend] = inspect(path, frames)
            records[backend] = dict(seconds=times, median_seconds=statistics.median(times), details=details, **quality)
        identical_audio = bool(np.array_equal(decoded_audio["libx264"], decoded_audio["nvenc"]))
        assert identical_audio, "Audio must not change when switching video encoder"
        assert records["nvenc"]["color_space"] == 1 and records["nvenc"]["color_range"] == 2
        assert "3" not in records["nvenc"]["picture_types"], "Sequential mux timestamps require no B-frame reordering"
        assert records["nvenc"]["rgb_psnr_db"] >= records["libx264"]["rgb_psnr_db"] - 0.5
        results.append(dict(sample=sample_path, encoders=records, decoded_aac_identical=identical_audio))
        print(json.dumps(results[-1]), flush=True)
        (output / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
