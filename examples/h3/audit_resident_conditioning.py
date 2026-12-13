"""Verify fresh resident encoding against the cached BF16 ablation inputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


def digest(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "ComfyUI"))
    import comfy.model_management as management
    import comfy.sd
    import comfy.utils

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    models = Path("/mnt/nvme2/comfyui/models")
    clip = comfy.sd.load_clip(
        [str(models / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")],
        clip_type=comfy.sd.CLIPType.MINIMAX,
        model_options={"load_device": device, "offload_device": device},
    )
    audio = comfy.sd.VAE(
        sd=comfy.utils.load_torch_file(str(models / "vae/minimax_h3_audio_vae_fp32.safetensors")), device=device
    )
    management.load_models_gpu([clip.patcher, audio.patcher], force_full_load=True)
    conditions = torch.load(args.root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)
    records = []
    for index in range(1, 5):
        condition = conditions[index]
        encoded = clip.encode_from_tokens_scheduled(clip.tokenize(condition["prompt"]))
        context, extras = encoded[0]
        actual = {"context": context.cpu(), "tags": extras["minimax_token_tags"].cpu()}
        row = {"index": index}
        for name, value in actual.items():
            row[name] = {
                "exact": value.dtype == condition[name].dtype and torch.equal(value, condition[name]),
                "fresh_sha256": digest(value),
                "cached_sha256": digest(condition[name]),
                "dtype": str(value.dtype),
            }
        records.append(row)
    args.output.write_text(json.dumps({"resident_encoding": records}, indent=2) + "\n")
    assert all(r[name]["exact"] for r in records for name in ("context", "tags")), records
    print(json.dumps({"resident_contexts_exact": 4, "token_tags_exact": 4}))


if __name__ == "__main__":
    main()
