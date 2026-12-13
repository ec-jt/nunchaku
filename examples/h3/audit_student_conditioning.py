"""Check fresh serving text encoding against the native study's cached inputs.

Run outside timed serving under the GPU phase lock. This uses the same resident
encoder, TF32 setting and CPU thread count as benchmark_resident_pipeline.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:7")
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Use a new evidence path")
    sys.path.insert(0, str(a.root / "ComfyUI"))
    import comfy.model_management as management
    import comfy.sd

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    source = Path("/mnt/nvme2/comfyui/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    cache = a.root / "artifacts/bf16-quality/original-conditioning.pt"
    conditions = torch.load(cache, map_location="cpu", weights_only=True)
    clip = comfy.sd.load_clip(
        [str(source)],
        clip_type=comfy.sd.CLIPType.MINIMAX,
        model_options={"load_device": device, "offload_device": device},
    )
    management.load_models_gpu([clip.patcher], force_full_load=True)
    result = dict(
        scope="Fresh encoder versus cached native-control inputs; independent untimed replay, not per-request instrumentation.",
        encoder=str(source),
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        device=str(device),
        normalization="Context cast to BF16 as consumed by every denoiser; modality tags flattened to int64.",
        rows=[],
    )
    for index in (3, 4, 1, 2):
        expected = dict(
            context=conditions[index]["context"].to(torch.bfloat16),
            tags=conditions[index]["tags"].flatten().long(),
        )
        for repeat in range(2):
            encoded = clip.encode_from_tokens_scheduled(clip.tokenize(conditions[index]["prompt"]))
            context, extras = encoded[0]
            actual = dict(
                context=context.cpu().to(torch.bfloat16),
                tags=extras["minimax_token_tags"].cpu().flatten().long(),
            )
            row = dict(
                index=index,
                repeat=repeat,
                exact={key: torch.equal(expected[key], actual[key]) for key in expected},
                cached_sha256={key: digest(value) for key, value in expected.items()},
                fresh_sha256={key: digest(value) for key, value in actual.items()},
            )
            result["rows"].append(row)
            a.output.write_text(json.dumps(result, indent=2) + "\n")
            if not all(row["exact"].values()):
                torch.save(dict(expected=expected, actual=actual), a.output.with_suffix(f".index-{index}-r{repeat}.pt"))
            print(json.dumps(row), flush=True)
    assert all(all(row["exact"].values()) for row in result["rows"]), "Fresh text encoding differs from cached controls"


if __name__ == "__main__":
    main()
