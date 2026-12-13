"""Compare the released Diffusers video decoder on fixed current BF16 latents."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKLMiniMaxH3
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    revision = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
    model_path = snapshot_download(
        "MiniMaxAI/MiniMax-H3",
        revision=revision,
        allow_patterns=["vae/*"],
        local_dir=root / "models/native-diffusers",
        max_workers=4,
    )
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(
            model_path,
            subfolder="vae",
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
    pixel_mean = torch.tensor((0.485, 0.456, 0.406), device="cuda").view(1, 3, 1, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225), device="cuda").view(1, 3, 1, 1, 1)
    results = []
    for index in (1, 4):
        group = "svdquant-quality/broad-bf16" if index == 1 else "fusion-acceptance/quality-ablation"
        sample = torch.load(root / f"artifacts/{group}/bf16/sample-{index}.pt", weights_only=True)
        current_path = root / f"artifacts/{group}/bf16-decoder-fp16-p{index}/decoded.pt"
        current = torch.load(current_path, weights_only=True)["video"]
        latents = sample["video"].cuda() * std + mean
        torch.cuda.synchronize()
        start = time.perf_counter()
        video = vae.decode(latents, return_dict=False)[0]
        video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
        video = (video[0].permute(1, 2, 3, 0)[:124] * 255).round().to(torch.uint8).cpu()
        seconds = time.perf_counter() - start
        assert video.shape == current.shape == (124, 768, 1344, 3)
        torch.save({"video": video, "sample": str(current_path)}, output / f"decoded-{index}.pt")
        # Accumulate framewise so comparison precision does not require GB-sized float64 copies.
        error_squared, error_absolute, maximum = 0.0, 0.0, 0.0
        for frame, reference in zip(video, current, strict=True):
            diff = frame.double() - reference.double()
            error_squared += float(diff.square().sum())
            error_absolute += float(diff.abs().sum())
            maximum = max(maximum, float(diff.abs().max()))
        mse = error_squared / video.numel()
        row = {
            "index": index,
            "source_revision": revision,
            "decoder_dtype": "float16 with released FP32 islands",
            "spatial_tiling": vae.use_tiling,
            "frames": len(video),
            "decode_seconds": seconds,
            "psnr_db": 10 * math.log10(255**2 / max(mse, 1e-30)),
            "mean_abs_8bit_levels": error_absolute / video.numel(),
            "max_abs_8bit_levels": maximum,
            "reference": str(current_path),
        }
        results.append(row)
        sheet = Image.new("RGB", (1344 * 2, 800 * 4), "#101724")
        draw = ImageDraw.Draw(sheet)
        for offset, frame in enumerate((0, 48, 96, 120)):
            for column, (name, frames) in enumerate((("Current FP16 VAE", current), ("Native Diffusers VAE", video))):
                draw.text((column * 1344 + 8, offset * 800 + 8), f"{name}, {frame / 24:.2f}s", fill="white")
                sheet.paste(Image.fromarray(frames[frame].numpy()), (column * 1344, offset * 800 + 28))
        sheet.save(output / f"p{index}-comparison.jpg", quality=95)
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
