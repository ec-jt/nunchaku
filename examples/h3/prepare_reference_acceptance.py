"""Encode identical one-/two-image reference fixtures for both H3 model routes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

    torch.set_num_threads(8)
    models = Path("/mnt/nvme2/comfyui/models")
    clip = comfy.sd.load_clip(
        [str(models / "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")],
        clip_type=comfy.sd.CLIPType.MINIMAX,
        model_options={"load_device": torch.device("cuda:0"), "offload_device": torch.device("cpu")},
    )
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models / "vae/minimax_h3_video_vae_fp16.safetensors")))
    images = root / "work/vdn-full-acceptance/prompts/reference"
    paths = sorted(images.rglob("*.png"))
    portrait = next(p for p in paths if p.stem == "ref-1")
    cafe = next(p for p in paths if p.stem == "ref-6")
    for count in (1, 2):
        selected = [portrait, cafe][:count]
        prompt = json.dumps(
            dict(
                subject_definitions={
                    "Subject1": "The adult woman in <Picture 1>, preserving her face, blonde hair and pink shirt."
                },
                summary="A woman lifts a cup of coffee, smiles and speaks to the camera.",
                retention_analysis="Preserve Subject1's appearance"
                + (" and the cafe interior of <Picture 2>." if count == 2 else "."),
                detailed_description="A continuous medium shot of Subject1 seated at a wooden table in "
                + ("the cafe in <Picture 2>" if count == 2 else "a sunny brick-walled cafe")
                + '. She lifts a white coffee cup, smiles, looks into the camera and says, "The coffee is ready." Her mouth moves naturally with the words. The camera stays steady.',
                overall_soundscape="Clear female speech: The coffee is ready. A quiet cup clink and soft cafe ambience.",
                non_diegetic_music="None.",
            )
        )
        refs = {
            f"ref_image_{i+1}": torch.from_numpy(np.array(Image.open(p).convert("RGB"))).float()[None] / 255
            for i, p in enumerate(selected)
        }
        result = MiniMaxH3ReferenceToVideo.execute(
            clip, prompt, 1344, 768, 124, vae=vae, ref_images=refs, ref_image_size="match"
        )
        context, extras = result[0][0]
        blocks = extras["minimax_refs"]
        conditions = [block["latent"].cpu().float() for block in blocks]
        assert len(conditions) == count and all(z.ndim == 5 and z.shape[2] == 1 for z in conditions)
        data = dict(
            prompt=prompt,
            prompt_embeds=context[0].cpu(),
            text_token_tags=extras["minimax_token_tags"].flatten().cpu(),
            keyframe_anchors=["ref"] * count,
            condition_latents=conditions,
        )
        torch.save(data, output / f"refs-{count}.pt")
        record = dict(
            reference_count=count,
            reference_shapes=[list(z.shape) for z in conditions],
            prompt=prompt,
            text_shape=list(data["prompt_embeds"].shape),
            inputs=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in selected],
            encoder="Qwen3VL32B NVFP4 AWQ",
            video_encoder="Comfy H3 FP16 VAE",
            resolution=[1344, 768],
            frames=124,
        )
        (output / f"refs-{count}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
