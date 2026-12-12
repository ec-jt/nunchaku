"""Full requests with a resident auxiliary GPU and distributed stock decoding.

Uses benchmark_layout arguments. H3_AUX_DEVICE must be outside the DiT ranks;
SP7 + one auxiliary GPU uses all eight cards. Startup is recorded separately.
Prompt encoding remains fresh on every request. MP4 export is separately timed.
"""

import json
import os
import sys
import time
from pathlib import Path

import benchmark_layout as benchmark
import torch
import torch.distributed as dist
from profile_components import export_mp4


def main():
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    aux = torch.device("cuda", int(os.environ.get("H3_AUX_DEVICE", world)))
    shared = os.environ.get("H3_SHARED_AUX") == "1" and world == 1 and aux.index == 0
    if (aux.index < world and not shared) or aux.index >= torch.cuda.device_count():
        raise ValueError("Reserve a visible auxiliary GPU outside the DiT rank devices")
    local = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    export_backend = os.environ.get("H3_EXPORT", "libx264")
    if export_backend not in ("libx264", "nvenc"):
        raise ValueError("Unknown video export backend")
    postprocess_mode = os.environ.get("H3_POSTPROCESS", "off")
    if postprocess_mode not in ("off", "video", "av"):
        raise ValueError("Unknown post-denoising schedule")
    if postprocess_mode != "off" and (export_backend != "nvenc" or shared):
        raise ValueError("Streaming requires NVENC and a separate resident auxiliary GPU")
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    original_sample = benchmark.sample
    state = {"calls": 0}

    def synchronize():
        torch.cuda.synchronize(local)
        if rank == 0 and aux != local:
            torch.cuda.synchronize(aux)

    def timed(fn):
        synchronize()
        start = time.perf_counter()
        value = fn()
        synchronize()
        return value, time.perf_counter() - start

    @torch.inference_mode()
    def sample(model, condition, *args, **kwargs):
        if "limit_steps" in kwargs:
            return original_sample(model, condition, *args, **kwargs)
        import comfy.model_management as management
        import comfy.sd
        import comfy.utils
        from calibrated_runtime import apply_calibrated_decoder
        from distributed_decoder import DistributedH3Decoder

        if "decoder" not in state:
            start = time.perf_counter()
            state["group"] = dist.new_group(backend="gloo") if dist.is_initialized() else None
            torch.set_num_threads(4)
            video = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.environ["H3_VIDEO_VAE"]), device=local)
            apply_calibrated_decoder(video, os.environ["H3_SVDQ_DECODER"])
            management.load_models_gpu([video.patcher], force_full_load=True)
            state["decoder"] = DistributedH3Decoder(video)
            if rank == 0:
                with torch.cuda.device(aux):
                    state["clip"] = comfy.sd.load_clip(
                        [os.environ["H3_TEXT_ENCODER"]],
                        clip_type=comfy.sd.CLIPType.MINIMAX,
                        model_options={"load_device": aux, "offload_device": aux},
                    )
                    state["audio"] = comfy.sd.VAE(
                        sd=comfy.utils.load_torch_file(os.environ["H3_AUDIO_VAE"]), device=aux
                    )
                    management.load_models_gpu([state["clip"].patcher, state["audio"].patcher], force_full_load=True)
                    if shared:
                        management.load_models_gpu(
                            [video.patcher, state["clip"].patcher, state["audio"].patcher], force_full_load=True
                        )
            synchronize()
            state["startup_seconds"] = time.perf_counter() - start
            torch.set_num_threads(1)
        group = state["group"]
        if group is not None:
            dist.barrier(group=group)
        synchronize()
        start = time.perf_counter()
        stages, payload = {}, [None]
        if rank == 0:
            torch.cuda.reset_peak_memory_stats(aux)
            torch.set_num_threads(8)

            def encode():
                with torch.cuda.device(aux):
                    clip = state["clip"]
                    encoded = clip.encode_from_tokens_scheduled(clip.tokenize(condition["prompt"]))
                    context, extras = encoded[0]
                    return dict(condition, context=context.cpu(), tags=extras["minimax_token_tags"].cpu())

            payload[0], stages["text_encode_resident"] = timed(encode)
            torch.set_num_threads(1)
        if group is not None:
            _, stages["conditioning_broadcast"] = timed(lambda: dist.broadcast_object_list(payload, src=0, group=group))
        result, stages["denoise_invocation"] = timed(lambda: original_sample(model, payload[0], *args, **kwargs))
        capture_post = rank == 0 and os.environ.get("H3_PROFILE_POSTDECODE") == "1" and state["calls"] == 1
        if capture_post:
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push("stage:post_denoise")

        def decode_audio():
            with torch.cuda.device(aux):
                return state["audio"].decode(result["audio"]).movedim(-1, 1)[0].float().cpu()

        if rank == 0:
            rate = getattr(
                state["audio"], "audio_sample_rate_output", getattr(state["audio"], "audio_sample_rate", 32000)
            )
        if postprocess_mode != "off" and rank == 0:
            from streaming_export import run_postprocess

            torch.set_num_threads(8)
            frames, audio, decoded_ready, post_stages, export_record = run_postprocess(
                state["decoder"],
                result["video"],
                decode_audio,
                rate,
                result,
                output / f"pipeline-{state['calls']}.mp4",
                local,
                overlap_audio=postprocess_mode == "av",
            )
            before_export = decoded_ready - start
            stages.update(post_stages)
        else:
            frames, stages["video_vae_distributed"] = timed(
                lambda: state["decoder"].decode(
                    result["video"], uint8=True, output_device=local if export_backend == "nvenc" else "cpu"
                )
            )
            if rank == 0:
                torch.set_num_threads(8)
                frames, stages["video_postprocess"] = timed(lambda: frames.flatten(0, 1)[: result["frames"]])
                audio, stages["audio_vae_resident"] = timed(decode_audio)
                before_export = time.perf_counter() - start
                if not torch.isfinite(audio).all():
                    raise RuntimeError("Non-finite decoded audio")
                exporter = export_mp4
                if export_backend == "nvenc":
                    from nvenc_export import export_mp4 as exporter
                export_record, stages["mp4_export"] = timed(
                    lambda: exporter(frames, audio, rate, output / f"pipeline-{state['calls']}.mp4")
                )
        if rank == 0:
            if capture_post:
                torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
            record = dict(
                repeat=state["calls"],
                seed=result["seed"],
                prompt=result["prompt"],
                stages_seconds=stages,
                to_decoded_av_seconds=before_export,
                to_mp4_seconds=time.perf_counter() - start,
                component_construction_seconds=state["startup_seconds"],
                denoise_seconds=result["denoise_seconds"],
                peak_memory_bytes=torch.cuda.max_memory_allocated(local),
                aux_peak_memory_bytes=torch.cuda.max_memory_allocated(aux),
                aux_gpu=aux.index,
                dit_gpus=world,
                total_gpus=world + int(not shared),
                auxiliary_shares_dit_gpu=shared,
                decoder=state["decoder"].last_record,
                pixel_conversion="gpu_uint8_exact",
                export_backend=export_backend,
                postprocess_mode=postprocess_mode,
                timing_note=(
                    "Streaming stage intervals overlap; decoded AV is readiness while export is in progress."
                    if postprocess_mode != "off"
                    else "Sequential decode and export stages."
                ),
                export_details=export_record,
                pixel_device=str(frames.device),
                video_shape=list(frames.shape),
                audio_shape=list(audio.shape),
                calibrated_decoder=os.environ["H3_SVDQ_DECODER"],
                stable_lowrank=os.environ.get("H3_STABLE_LOWRANK") == "1",
            )
            (output / f"pipeline-{state['calls']}.json").write_text(json.dumps(record, indent=2))
            print(json.dumps({"pipeline": record}), flush=True)
            if os.environ.get("H3_SAVE_MEDIA") == "1":
                # Evidence export is outside both reported request timers.
                torch.save(dict(video=frames, audio=audio, sample_rate=rate), output / f"decoded-{state['calls']}.pt")
            torch.set_num_threads(1)
        if group is not None:
            dist.barrier(group=group)
        state["calls"] += 1
        return result

    benchmark.sample = sample
    benchmark.main()


if __name__ == "__main__":
    main()
