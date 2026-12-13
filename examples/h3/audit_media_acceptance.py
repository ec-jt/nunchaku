"""Container, stereo amplitude and unprompted speech diagnostics, not perceptual acceptance."""

import argparse
import json
from pathlib import Path

import av
import numpy as np
import torch
from scipy.signal import resample_poly


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--asr", action="store_true")
    p.add_argument("--cache")
    args = p.parse_args()
    torch.set_num_threads(4)
    model = processor = None
    if args.asr:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained("openai/whisper-small", cache_dir=args.cache)
        model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", cache_dir=args.cache).eval()
    rows = []
    for name in args.videos:
        path = Path(name)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            width, height, rate = stream.width, stream.height, float(stream.average_rate)
            times = [float(frame.pts * frame.time_base) for frame in container.decode(video=0)]
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            sample_rate = stream.sample_rate
            source_channels = len(stream.codec_context.layout.channels)
            source_layout = stream.codec_context.layout.name
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sample_rate)
            arrays, audio_times = [], []
            for frame in container.decode(audio=0):
                audio_times.append(float(frame.pts * frame.time_base))
                arrays.extend(f.to_ndarray() for f in resampler.resample(frame))
            arrays.extend(f.to_ndarray() for f in resampler.resample(None))
        audio = np.concatenate(arrays, axis=1)
        rms = np.sqrt(np.mean(np.square(audio.astype(np.float64)), axis=1))
        duration = len(times) / rate
        row = dict(
            path=str(path),
            frames=len(times),
            size=[width, height],
            fps=rate,
            video_start=times[0],
            video_duration=duration,
            video_timestamps_uniform=bool(np.allclose(times, np.arange(len(times)) / rate, atol=1e-7)),
            audio_start=audio_times[0],
            audio_samples=audio.shape[1],
            sample_rate=sample_rate,
            stereo=source_channels == 2,
            source_channels=source_channels,
            source_channel_layout=source_layout,
            audio_duration=audio.shape[1] / sample_rate,
            audio_finite=bool(np.isfinite(audio).all()),
            audio_rms=rms.tolist(),
            audio_peak=float(np.max(np.abs(audio))),
            clipping_fraction=float(np.mean(np.abs(audio) >= 1)),
            stereo_difference_rms=float(np.sqrt(np.mean((audio[0] - audio[1]) ** 2))),
        )
        hop = sample_rate // 10
        row["audio_rms_per_100ms"] = [
            float(np.sqrt(np.mean(audio[:, a : a + hop] ** 2))) for a in range(0, audio.shape[1], hop)
        ]
        if model is not None:
            mono = audio.mean(0)
            gain = 0.1 / max(float(np.sqrt(np.mean(mono**2))), 1e-8)
            # PyAV resampling avoids assuming that input rates divide 16 kHz.
            import math

            divisor = math.gcd(sample_rate, 16000)
            mono = resample_poly(mono * gain, 16000 // divisor, sample_rate // divisor).astype(np.float32)
            features = processor(mono, sampling_rate=16000, return_tensors="pt")
            generated = model.generate(
                features.input_features, language="en", task="transcribe", return_timestamps=True, max_new_tokens=128
            )
            row["asr"] = dict(
                transcript=processor.batch_decode(generated, skip_special_tokens=True)[0],
                timestamp_tokens=processor.batch_decode(generated, decode_with_timestamps=True)[0],
                gain=gain,
                model="openai/whisper-small",
                expected_text_supplied=False,
            )
        rows.append(row)
        print(json.dumps(row), flush=True)
        Path(args.output).write_text(
            json.dumps(
                dict(
                    rows=rows,
                    scope="Decoded container and unprompted ASR diagnostics. Not listening-quality or lip-sync acceptance.",
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
