"""Operation counts for standard dense H3. No private Nunchux settings assumed."""

import argparse
import json
from pathlib import Path

# Check against the pinned transformer config when a checkout is available.
MODEL = dict(
    num_layers=50, hidden_size=5376, ffn_dim=14336, num_attention_heads=56, attention_head_dim=128, patch_size=[1, 2, 2]
)
# GPU counts and timing from Nunchux's 23 September MI355X post.
MI355X = {124: [7.30, 5.46, 2.50, 1.33], 243: [19.34, 12.80, 6.01, 3.01], 362: [36.16, 22.65, 10.52, 5.39]}


def work(width, height, frames):
    if width % 32 or height % 32 or frames < 5 or (frames - 5) % 17:
        raise ValueError("Expected the H3 spatial and temporal grid")
    t = (frames - 5) // 17 * 5 + 2
    n = t * (height // 32) * (width // 32)
    h = MODEL["hidden_size"]
    d = MODEL["num_attention_heads"] * MODEL["attention_head_dim"]
    depth = MODEL["num_layers"]
    # Four attention projections and three SwiGLU matrices.
    linear = 2 * n * depth * (4 * h * d + 3 * h * MODEL["ffn_dim"]) / 1e15
    # Bidirectional QK and PV. Only the video x video part is counted.
    attention = 4 * n * n * d * depth / 1e15
    return dict(
        width=width,
        height=height,
        frames=frames,
        video_tokens=n,
        linear_petaops_per_step=linear,
        attention_petaops_per_step=attention,
        eight_petaops=8 * (linear + attention),
        fifty_petaops=50 * (linear + attention),
    )


def report():
    cloud = []
    for frames, seconds in MI355X.items():
        x = work(1344, 768, frames)
        for gpus, t in zip((1, 2, 4, 8), seconds):
            peak = gpus * 10.1
            cloud.append(
                dict(
                    **x,
                    gpus=gpus,
                    seconds=t,
                    peak_dense_petaops_s=peak,
                    peak_equivalent_steps=t * peak * 8 / x["eight_petaops"],
                    eight_fraction_of_peak=x["eight_petaops"] / (peak * t),
                    fifty_ideal_seconds=x["fifty_petaops"] / peak,
                )
            )
    laptop = []
    for frames in (107, 124):
        x = work(832, 480, frames)
        t = frames / 24 / 1.05
        laptop.append(
            dict(
                **x,
                assumed_fps=24,
                reported_realtime_factor=1.05,
                implied_seconds=t,
                required_petaops_s_at_eight=x["eight_petaops"] / t,
                ideal_seconds_at_assumed_dense_912_tops=x["eight_petaops"] / 0.912,
            )
        )
    x = work(1344, 768, 124)
    desktop = [
        dict(gpus=g, assumed_dense_petaops_s=g * 1.676, ideal_eight_seconds=x["eight_petaops"] / (g * 1.676))
        for g in (7, 8)
    ]
    return dict(
        scope="Conventional dense video-only matmuls. FMA counts twice. No audio/text, LoRA, norms, softmax, memory, communications or decoding. Estimates assume stated nominal peaks and identical work every step. Laptop frame counts and peak conversions are scenarios. No inferred sampler or measured timings on our GPUs.",
        model=MODEL,
        mi355x=cloud,
        laptop_scenarios=laptop,
        desktop_scenarios=desktop,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transformer", type=Path)
    args = p.parse_args()
    if args.transformer:
        cfg = json.loads((args.transformer / "config.json").read_text())
        if not all(cfg.get(k) == v for k, v in MODEL.items()):
            raise ValueError("Different H3 architecture")
    print(json.dumps(report(), indent=2, allow_nan=False))
