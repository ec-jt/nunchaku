"""Time full VC including preparation at real captured head/sequence layouts."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from benchmark_research import error, measure


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--captures", nargs="+", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.root) / "ComfyUI"))
    torch.set_num_threads(1)
    import comfy_kitchen as ck
    from sageattn3 import sageattn3_blackwell
    from vc_attention import vc_attention, video_permutation

    records = []
    for path in a.captures:
        data = torch.load(path, weights_only=True)
        for heads in sorted(set([7, data["q"].shape[1]])):
            q, k, v = [
                data[name][:, :heads].cuda().transpose(0, 1).unsqueeze(0).contiguous() for name in ["q", "k", "v"]
            ]
            indices = torch.linspace(0, q.shape[2] - 1, 257, device="cuda").round().long()
            reference = F.scaled_dot_product_attention(q[:, :, indices], k, v)
            start, stop = next((x, y) for x, y, kind in data["geometry"]["segments"] if kind == "video")
            grouping, order = measure(lambda: video_permutation(v, start, stop), repeats=3)
            smooth = data["step"] < 2
            # The pinned upstream Sage3 descriptor uses a 32-bit batch stride.
            # Guard before launch: an illegal TMA descriptor poisons the context.
            correction_elements = heads * ((q.shape[2] + 127) // 128) * ((k.shape[2] + 127) // 128 * 128)
            sage_chunk = 28 if correction_elements >= 2**31 else heads

            def sage():
                if sage_chunk == heads:
                    return sageattn3_blackwell(q, k.clone(), v, is_causal=False)
                return torch.cat(
                    [
                        sageattn3_blackwell(
                            q[:, i : i + sage_chunk].contiguous(),
                            k[:, i : i + sage_chunk].contiguous().clone(),
                            v[:, i : i + sage_chunk].contiguous(),
                            is_causal=False,
                        )
                        for i in range(0, heads, sage_chunk)
                    ],
                    dim=1,
                )

            variants = {
                "int8": lambda: ck.int8_attention(q, k, v),
                "sage3" if sage_chunk == heads else "sage3_head_chunks": sage,
                "vc_previous": lambda: vc_attention(
                    q, k, v, smooth=smooth, permutation=order if smooth else None, native_preprocess=True
                ),
                "vc_fused_qk": lambda: vc_attention(
                    q, k, v, smooth=smooth, permutation=order if smooth else None, native_preprocess=True, fused_qk=True
                ),
                "vc_three_pass": lambda: vc_attention(
                    q,
                    k,
                    v,
                    smooth=smooth,
                    permutation=order if smooth else None,
                    native_preprocess=True,
                    fused_qk=True,
                    three_pass=True,
                ),
            }
            for name, fn in variants.items():
                timing, out = measure(fn, repeats=5)
                row = dict(
                    capture=str(path),
                    shape=list(q.shape),
                    step=data["step"],
                    variant=name,
                    grouping_backend=os.environ.get("H3_VC_GROUPING", "deterministic"),
                    smooth=smooth,
                    head_chunk_size=sage_chunk if name.startswith("sage3") else heads,
                    grouping_ms=grouping["median_ms"] if smooth and name.startswith("vc") else 0,
                    median_ms_plus_grouping=timing["median_ms"]
                    + (grouping["median_ms"] if smooth and name.startswith("vc") else 0),
                    **timing,
                    **error(out[:, :, indices], reference),
                )
                print(json.dumps(row), flush=True)
                records.append(row)
                Path(a.output).write_text(json.dumps(records, indent=2))
                del out
            q = k = v = reference = order = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
