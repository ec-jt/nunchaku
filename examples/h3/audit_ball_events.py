"""Fixture-specific orange-ball trajectory and audio onset diagnostic.

The color tracker can fail under occlusion, blur or similar-colored objects.
Its curve is shown for review, not used as an automatic physical-quality score.
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from scipy.ndimage import find_objects, label
from scipy.signal import find_peaks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(args.videos), 1, figsize=(12, 3 * len(args.videos)), squeeze=False)
    rows = []
    for ax, path in zip(axes[:, 0], args.videos):
        times, xs, ys, areas = [], [], [], []
        with av.open(path) as c:
            video_frames = [
                (float(f.pts * f.time_base), np.asarray(f.to_image().resize((672, 384)))) for f in c.decode(video=0)
            ]
        background = np.median(np.stack([rgb for _, rgb in video_frames]), axis=0) / 255
        for timestamp, array in video_frames:
            rgb = array.astype(float) / 255
            r, g, b = rgb.transpose(2, 0, 1)
            mask = (r > g * 1.35) & (g > b * 1.15) & (r > 0.2) & (r - b > 0.12)
            # Reject the static brown brickwork in the full-VC fixture.
            mask &= np.max(np.abs(rgb - background), axis=-1) > 0.07
            regions, _ = label(mask)
            sizes = np.bincount(regions.ravel())
            sizes[0] = 0
            candidates = []
            for region, box in enumerate(find_objects(regions), 1):
                if box is None:
                    continue
                height, width = [s.stop - s.start for s in box]
                if 40 < sizes[region] < 5000 and 0.5 < width / height < 2 and sizes[region] / (width * height) > 0.4:
                    candidates.append(region)
            best = max(candidates, key=lambda region: sizes[region]) if candidates else None
            y, x = np.nonzero(regions == best) if best is not None else ([], [])
            times.append(timestamp)
            xs.append(float(np.mean(x)) if len(x) else None)
            ys.append(float(np.mean(y)) if len(y) else None)
            areas.append(int(len(x)))
        with av.open(path) as c:
            sr = c.streams.audio[0].sample_rate
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
            arrays = [z.to_ndarray() for f in c.decode(audio=0) for z in resampler.resample(f)]
            arrays.extend(z.to_ndarray() for z in resampler.resample(None))
        audio = np.concatenate(arrays, axis=1)
        hop = sr // 100
        energy = np.array([np.sqrt(np.mean(audio[:, i : i + hop] ** 2)) for i in range(0, audio.shape[1], hop)])
        peaks, _ = find_peaks(energy, distance=20, prominence=max(float(energy.max()) * 0.1, 1e-5))
        row = dict(
            path=path,
            video_seconds=times,
            orange_center_x_at_672px=xs,
            orange_center_y_at_384px=ys,
            detected_area_pixels=areas,
            audio_rms_hop_seconds=0.01,
            audio_rms=energy.tolist(),
            prominent_audio_peaks_seconds=(peaks / 100).tolist(),
            note="Color trajectory and audio energy only. Orange detection can fail; peaks need not be ball impacts.",
        )
        rows.append(row)
        ax.plot(
            times, np.array([np.nan if y is None else y for y in ys]), color="#2463b5", label="Orange center (image y)"
        )
        ax.invert_yaxis()
        ax.set_ylabel("Image y at 384px")
        ax.set_title(Path(path).parent.name)
        sound = ax.twinx()
        sound.plot(np.arange(len(energy)) / 100, energy, color="#cf6334", alpha=0.7, label="Audio RMS")
        sound.scatter(peaks / 100, energy[peaks], s=20, color="#cf6334")
        sound.set_ylabel("Audio RMS")
        ax.set_xlim(0, 5.17)
        ax.set_xlabel("Seconds")
        ax.grid(alpha=0.2)
    fig.suptitle("Ball-motion fixture: visual trajectory and sound energy (diagnostic only)")
    fig.tight_layout()
    fig.savefig(output / "motion-audio.png", dpi=160)
    (output / "results.json").write_text(json.dumps(dict(rows=rows), indent=2))


if __name__ == "__main__":
    main()
