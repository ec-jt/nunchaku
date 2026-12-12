"""Actual text-to-MP4 wall time with resident DiT and staged encoder/VAEs.

Accepts benchmark_layout arguments. Use a full DiT warmup and at least two
repeats: the first pipeline call warms component kernels. The encoder is moved
off GPU before denoising so its workspace does not compete with the DiT.
CPU checkpoint construction is reported separately; GPU transfers stay timed.
"""

import json
import os
import sys
import time
from pathlib import Path

import benchmark_layout as benchmark
import torch
import torch.distributed as dist
from profile_components import export_mp4, timed


def main():
    rank = int(os.environ.get("RANK", 0))
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    root = Path(sys.argv[sys.argv.index("--comfy") + 1]).resolve().parent
    original_sample = benchmark.sample
    state = {"calls": 0}

    @torch.inference_mode()
    def sample(model, condition, *args, **kwargs):
        if "limit_steps" in kwargs:
            return original_sample(model, condition, *args, **kwargs)
        import comfy.model_management as management
        import comfy.sd
        import comfy.utils

        if "group" not in state:
            state["group"] = dist.new_group(backend="gloo") if dist.is_initialized() else None
            if rank == 0:
                started = time.perf_counter()
                # These are the same checkpoints used by prepare_conditioning/decode.
                encoder = os.environ["H3_TEXT_ENCODER"]
                state["clip"] = comfy.sd.load_clip(
                    [encoder],
                    clip_type=comfy.sd.CLIPType.MINIMAX,
                    model_options={"load_device": torch.device("cuda:0"), "offload_device": torch.device("cpu")},
                )
                state["video"] = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.environ["H3_VIDEO_VAE"]))
                if os.environ.get("H3_SVDQ_DECODER"):
                    from calibrated_runtime import apply_calibrated_decoder

                    apply_calibrated_decoder(state["video"], os.environ["H3_SVDQ_DECODER"])
                state["audio"] = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.environ["H3_AUDIO_VAE"]))
                state["component_construction_seconds"] = time.perf_counter() - started
        group = state["group"]
        if group is not None:
            dist.barrier(group=group)
        stages = {}
        pipeline_start = time.perf_counter()
        payload = [None]
        if rank == 0:
            torch.set_num_threads(8)
            clip = state["clip"]
            encoded, stages["text_encode_including_gpu_load"] = timed(
                lambda: clip.encode_from_tokens_scheduled(clip.tokenize(condition["prompt"]))
            )
            context, extras = encoded[0]
            fresh = dict(condition, context=context.cpu(), tags=extras["minimax_token_tags"].cpu())
            payload[0] = fresh
            _, stages["encoder_and_prior_vae_offload"] = timed(management.unload_all_models)
            del encoded, context, extras
            torch.set_num_threads(1)
        started = time.perf_counter()
        if group is not None:
            dist.broadcast_object_list(payload, src=0, group=group)
        stages["conditioning_broadcast"] = time.perf_counter() - started
        result, stages["denoise_invocation"] = timed(lambda: original_sample(model, payload[0], *args, **kwargs))
        if rank == 0:
            torch.set_num_threads(8)
            frames, stages["video_vae_including_gpu_load"] = timed(lambda: state["video"].decode(result["video"]))
            if not torch.isfinite(frames).all():
                raise RuntimeError("Non-finite decoded video")
            if frames.ndim == 5:
                frames = frames.flatten(0, 1)
            frames, stages["video_postprocess"] = timed(
                lambda: (frames[: result["frames"]].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            )
            audio, stages["audio_vae_including_gpu_load"] = timed(
                lambda: state["audio"].decode(result["audio"]).movedim(-1, 1)[0].float().cpu()
            )
            before_export = time.perf_counter() - pipeline_start
            if not torch.isfinite(audio).all():
                raise RuntimeError("Non-finite decoded audio")
            rate = getattr(
                state["audio"], "audio_sample_rate_output", getattr(state["audio"], "audio_sample_rate", 32000)
            )
            _, stages["mp4_export"] = timed(
                lambda: export_mp4(frames, audio, rate, output / f"pipeline-{state['calls']}.mp4")
            )
            record = dict(
                repeat=state["calls"],
                seed=result["seed"],
                prompt=result["prompt"],
                stages_seconds=stages,
                to_decoded_av_seconds=before_export,
                to_mp4_seconds=time.perf_counter() - pipeline_start,
                component_construction_seconds=state["component_construction_seconds"],
                denoise_seconds=result["denoise_seconds"],
                peak_memory_bytes=torch.cuda.max_memory_allocated(),
                video_shape=list(frames.shape),
                audio_shape=list(audio.shape),
                root=str(root),
                calibrated_decoder=os.environ.get("H3_SVDQ_DECODER"),
            )
            (output / f"pipeline-{state['calls']}.json").write_text(json.dumps(record, indent=2))
            print(json.dumps({"pipeline": record}), flush=True)
            torch.set_num_threads(1)
        if group is not None:
            dist.barrier(group=group)
        state["calls"] += 1
        return result

    benchmark.sample = sample
    benchmark.main()


if __name__ == "__main__":
    main()
