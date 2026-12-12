"""Compare grouping and frozen-input VC repeatability on real H3 captures."""

import argparse
import json
from pathlib import Path

import torch
from benchmark_research import measure
from vc_attention import vc_attention, video_permutation


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capture", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    data = torch.load(a.capture, weights_only=True)
    q, k, v = [data[name].cuda().transpose(0, 1).unsqueeze(0).contiguous() for name in ("q", "k", "v")]
    start, stop = next((x, y) for x, y, kind in data["geometry"]["segments"] if kind == "video")
    rows = []
    for backend in ("eager", "deterministic"):
        timing, order = measure(lambda: video_permutation(v, start, stop, backend=backend), repeats=5)
        orders = [video_permutation(v, start, stop, backend=backend) for _ in range(3)]
        out = [vc_attention(q, k, v, permutation=order, native_preprocess=True, fused_qk=True) for _ in range(3)]
        row = dict(
            backend=backend,
            shape=list(q.shape),
            dtype=str(q.dtype),
            **timing,
            permutation_equal=[bool(torch.equal(order, other)) for other in orders],
            changed_positions=[int((order != other).sum()) for other in orders],
            fixed_permutation_attention_equal=[bool(torch.equal(out[0], other)) for other in out[1:]],
            nonvideo_unchanged=bool(
                torch.equal(order[..., :start], torch.arange(start, device=v.device).expand_as(order[..., :start]))
            )
            and bool(
                torch.equal(
                    order[..., stop:], torch.arange(stop, v.shape[2], device=v.device).expand_as(order[..., stop:])
                )
            ),
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
        Path(a.output).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
