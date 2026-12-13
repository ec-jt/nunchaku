"""Compare released H3 students through the native modular denoising pipeline.

Text conditioning, explicit initial noise and downstream decoding are shared.
This independently exercises native layout, timestep, loop and unpack stages;
it is a denoiser-quality control, not a text-to-MP4 serving benchmark.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import diffusers
import torch
from accelerate import dispatch_model
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3NoKeyframeAnchorsStep,
    MiniMaxH3PrepareConditionLatentsStep,
    MiniMaxH3PrepareLatentsStep,
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3Ref2VAPrepareLatentsStep,
    MiniMaxH3Ref2VAPrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
)
from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3AfterDenoiseStep
from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep, MiniMaxH3Ref2VADenoiseStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.modular_pipelines.modular_pipeline import SequentialPipelineBlocks


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class QualityPipeline(MiniMaxH3ModularPipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda:0")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--arm", required=True, choices=("native50", "pdd8", "smd8"))
    p.add_argument("--adapter-root")
    p.add_argument("--task", choices=("t2va", "ref2va"), default="t2va")
    p.add_argument("--conditioning", required=True)
    p.add_argument("--indices", default="1,2,3,4")
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--seed-bases", help="Comma-separated bases; keeps one loaded model across all seeds")
    p.add_argument("--fixed-seed", type=int, help="Use one explicit seed for every reference fixture")
    p.add_argument("--export-transformer", help="Save the fused SMD transformer for subsequent calibration")
    p.add_argument("--devices", type=int, default=4)
    p.add_argument("--output", required=True)
    p.add_argument("--capture-eight-step-targets", action="store_true")
    a = p.parse_args()
    if a.capture_eight_step_targets and (a.arm != "native50" or a.task != "t2va"):
        p.error("Trajectory capture requires native50 T2VA")
    if a.task == "ref2va" and a.arm == "pdd8":
        p.error("The FL2VA PDD adapter is not a dedicated Ref2VA student")
    if a.fixed_seed is not None and (a.task != "ref2va" or a.seed_bases):
        p.error("A fixed seed is only supported for a single reference-fixture pass")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    block_map = {
        "no_keyframe_anchors": MiniMaxH3NoKeyframeAnchorsStep(),
        "prepare_layout": MiniMaxH3PrepareLayoutStep(),
        "prepare_latents": MiniMaxH3PrepareLatentsStep(),
        "set_timesteps": MiniMaxH3SetTimestepsStep(),
        "denoise": MiniMaxH3DenoiseStep(),
        "after_denoise": MiniMaxH3AfterDenoiseStep(),
    }
    if a.task == "ref2va":
        block_map = {
            "prepare_layout": MiniMaxH3Ref2VAPrepareLayoutStep(),
            "prepare_condition": MiniMaxH3PrepareConditionLatentsStep(),
            "prepare_latents": MiniMaxH3PrepareLatentsStep(),
            "prepend_reference": MiniMaxH3Ref2VAPrepareLatentsStep(),
            "set_timesteps": MiniMaxH3SetTimestepsStep(),
            "denoise": MiniMaxH3Ref2VADenoiseStep(),
            "after_denoise": MiniMaxH3AfterDenoiseStep(),
        }
    blocks = SequentialPipelineBlocks.from_blocks_dict(block_map)
    # This pinned release stores a modular index (three-item component specs)
    # under model_index.json. Pass it explicitly; the generic fallback treats
    # that filename as a conventional two-item pipeline index.
    index = json.loads((Path(a.model) / "model_index.json").read_text())
    pipe = QualityPipeline(blocks=blocks, pretrained_model_name_or_path=a.model, modular_config_dict=index)
    component_name = "transformer_ref" if a.task == "ref2va" else "transformer"
    pipe.load_components(
        names=[component_name, "scheduler", "audio_scheduler"],
        dtype=torch.bfloat16,
        pretrained_model_name_or_path=a.model,
    )
    model = getattr(pipe, component_name)
    identity = {"arm": a.arm, "task": a.task, "diffusers": diffusers.__version__, "adapter": None}
    nfe = 50 if a.arm == "native50" else 8
    if a.arm != "native50":
        root = Path(a.adapter_root)
        sys.path.insert(0, str(root))
        if a.arm == "pdd8":
            assert file_digest(root / "minimax_h3_pdd.py") == (
                "7a4c04bd364f84c1e6dfecf816bdd991eb7092e3c69693fea64b8e6db778e4c9"
            )
            from minimax_h3_pdd import apply_pdd_lora

            weight = root / "MiniMax-H3-FL2VA-Acc-8Step.safetensors"
            assert apply_pdd_lora(model, str(weight), pipe.scheduler.shift, pipe.audio_scheduler.shift) == 8
        else:
            from h3_lora import apply_h3_lora
            from tools.infer_minimax_h3 import install_explicit_schedule, raw_sigma_grid, shifted_sigma_grid

            spec = json.loads((root / "sampling.json").read_text())
            sampler = spec["sampler"]
            assert sampler["condition_mode"] == a.task and sampler["student_sample_steps"] == 8
            weight = root / "smd_lora.safetensors"
            rank, alpha = apply_h3_lora(model, weight, scale=1.0, fuse=True)
            raw = raw_sigma_grid(8, sampler["final_step_size_scale"])
            for name, shift in (("scheduler", sampler["video_shift"]), ("audio_scheduler", sampler["audio_shift"])):
                scheduler = getattr(pipe, name)
                scheduler.set_shift(shift)
                install_explicit_schedule(scheduler, shifted_sigma_grid(raw, shift))
            identity.update(source=json.loads((root / "source-manifest.json").read_text()), rank=rank, alpha=alpha)
        identity["adapter"] = {"path": str(weight), "sha256": file_digest(weight)}
    if a.export_transformer:
        if a.arm != "smd8" or Path(a.export_transformer).exists():
            raise ValueError("Export requires SMD8 and a new destination")
        model.save_pretrained(a.export_transformer, max_shard_size="5GB")
        print(json.dumps({"exported_transformer": a.export_transformer}), flush=True)
    device_map = {name: 0 for name, _ in model.named_children() if name != "transformer_blocks"}
    for i in range(len(model.transformer_blocks)):
        device_map[f"transformer_blocks.{i}"] = min(a.devices - 1, i * a.devices // len(model.transformer_blocks))
    dispatch_model(model, device_map=device_map).eval().requires_grad_(False)
    identity["device_map"] = device_map
    (out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    if a.task == "ref2va":
        conditions = {}
        for index in map(int, a.indices.split(",")):
            path = Path(a.conditioning) / f"refs-{index}.pt"
            fixture = torch.load(path, map_location="cpu", weights_only=True)
            conditions[index] = dict(
                context=fixture["prompt_embeds"][None],
                tags=fixture["text_token_tags"],
                prompt=fixture["prompt"],
                condition_latents=fixture["condition_latents"],
                fixture_sha256=file_digest(path),
            )
    else:
        conditions = torch.load(a.conditioning, map_location="cpu", weights_only=True)
    state = {}

    def before_forward(module, args, kwargs):
        if state["calls"] == 0:
            state["first_inputs"] = {k: digest(v) for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
        if a.capture_eight_step_targets:
            from recovery_targets import unpack_native

            state["trajectory"].append(
                unpack_native(kwargs["hidden_states"], kwargs["audio_hidden_states"], pipe.patch_size)
            )

    def after_forward(module, args, result):
        state["calls"] += 1
        for device in range(a.devices):
            torch.cuda.synchronize(device)
        state["progress"].append({"step": state["calls"], "seconds": time.perf_counter() - state["start"]})
        print(json.dumps({"index": state["index"], **state["progress"][-1]}), flush=True)

    model.register_forward_pre_hook(before_forward, with_kwargs=True)
    model.register_forward_hook(after_forward)
    seed_bases = list(map(int, a.seed_bases.split(","))) if a.seed_bases else [a.seed_base]
    cases = [
        (index, a.fixed_seed if a.fixed_seed is not None else base + index)
        for base in seed_bases
        for index in map(int, a.indices.split(","))
    ]
    for index, seed in cases:
        condition = conditions[index]
        rng = torch.Generator(device="cpu").manual_seed(seed)
        video_noise = torch.randn((1, 24, 37, 48, 84), generator=rng)
        audio_noise = torch.randn((1, 32, 2, 207), generator=rng)
        extra = {}
        if a.task == "ref2va":
            extra = dict(
                normalized_references=[SimpleNamespace(kind="image") for _ in condition["condition_latents"]],
                condition_latents=condition["condition_latents"],
                audio_condition_latents=[],
            )
        for device in range(a.devices):
            torch.cuda.synchronize(device)
        state.update(index=index, calls=0, progress=[], trajectory=[], start=time.perf_counter())
        result = pipe(
            prompt_embeds=condition["context"].to("cuda:0", torch.bfloat16),
            text_token_tags=condition["tags"].flatten().cpu(),
            height=768,
            width=1344,
            num_frames=124,
            num_inference_steps=nfe + 1,
            latents=video_noise,
            audio_latents=audio_noise[0].permute(1, 0, 2).contiguous(),
            generator=rng,
            output=["latents", "audio_latents"],
            **extra,
        )
        for device in range(a.devices):
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - state["start"]
        assert state["calls"] == nfe
        video = result["latents"].cpu()
        audio = result["audio_latents"].permute(1, 0, 2)[None].contiguous().cpu()
        assert video.shape == video_noise.shape and audio.shape == audio_noise.shape
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()
        receipt = dict(
            arm=a.arm,
            task=a.task,
            index=index,
            prompt=condition["prompt"],
            seed=seed,
            width=1344,
            height=768,
            frames=124,
            steps=nfe,
            executed_steps=state["calls"],
            cfg=1.0,
            denoise_seconds=elapsed,
            progress=state["progress"],
            noise_sha256={"video": digest(video_noise), "audio": digest(audio_noise)},
            conditioning_sha256={"context": digest(condition["context"]), "tags": digest(condition["tags"])},
            output_sha256={"video": digest(video), "audio": digest(audio)},
            first_forward_inputs=state["first_inputs"],
            video_sigmas=pipe.scheduler.sigmas.cpu().tolist(),
            audio_sigmas=pipe.audio_scheduler.sigmas.cpu().tolist(),
            pipeline="Native modular layout, prepare, timestep, denoise and unpack stages; common cached text/decoder",
            identity=identity,
        )
        if a.task == "ref2va":
            receipt.update(
                fixture_sha256=condition["fixture_sha256"],
                reference_latent_sha256=[digest(z) for z in condition["condition_latents"]],
                reference_count=len(condition["condition_latents"]),
            )
        name = f"sample-{index}-seed-{seed}" if len(seed_bases) > 1 else f"sample-{index}"
        torch.save(dict(video=video, audio=audio, **receipt), out / f"{name}.pt")
        if a.capture_eight_step_targets:
            from recovery_targets import make_targets

            assert torch.equal(state["trajectory"][0][0], video_noise)
            assert torch.equal(state["trajectory"][0][1], audio_noise)
            receipt["timing_scope"] = "Instrumented trajectory capture; not a latency benchmark"
            targets = make_targets(
                state["trajectory"], (video, audio), pipe.scheduler.sigmas, pipe.audio_scheduler.sigmas, receipt
            )
            torch.save(targets, out / f"{name}-targets.pt")
            state["trajectory"].clear()
        (out / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"saved": index, "seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
