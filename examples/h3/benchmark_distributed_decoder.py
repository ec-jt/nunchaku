"""Compare stock and distributed decoding on identical latents/FP4 weights."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--samples", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--diagnostic", action="store_true", help="Record discrepancies without accepting the path")
    parser.add_argument("--uint8", action="store_true", help="Quantize display pixels before copying them to CPU")
    parser.add_argument("--output-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--stream", action="store_true", help="Check every finalized frame batch against stock output")
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.model_management as management
    import comfy.sd
    import comfy.utils
    from calibrated_runtime import apply_calibrated_decoder
    from distributed_decoder import DistributedH3Decoder

    rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    cpu_group = dist.new_group(backend="gloo")
    vae = comfy.sd.VAE(
        sd=comfy.utils.load_torch_file("/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors"),
        device=torch.device("cuda", rank),
    )
    apply_calibrated_decoder(vae, root / "models/h3-decoder-full-svdq-r32")
    management.load_models_gpu([vae.patcher], force_full_load=True)
    decoder = DistributedH3Decoder(vae)
    records = []
    for path in args.samples:
        sample = torch.load(path, weights_only=True)
        baseline_times, parallel_times = [], []
        baseline = None
        serial_repeat_mse = None
        if rank == 0:
            for repeat in range(3):
                torch.cuda.synchronize()
                started = time.perf_counter()
                previous = baseline
                baseline = vae.decode(sample["video"])
                torch.cuda.synchronize()
                if repeat:
                    baseline_times.append(time.perf_counter() - started)
                if repeat == 2:
                    serial_repeat_mse = float((baseline - previous).square().mean())
                del previous
        dist.barrier(group=cpu_group)
        for repeat in range(4):
            emitted = []

            def collect(frames, start):
                # Clone on the producer stream; inspect only after decode completes.
                emitted.append((start, frames.clone()))

            torch.cuda.synchronize()
            started = time.perf_counter()
            candidate = decoder.decode(
                sample["video"],
                uint8=args.uint8,
                output_device=torch.device("cuda", rank) if args.output_device == "cuda" else "cpu",
                on_frames=collect if args.stream and rank == 0 else None,
            )
            torch.cuda.synchronize()
            if repeat:
                parallel_times.append(time.perf_counter() - started)
            dist.barrier(group=cpu_group)
        if rank == 0:
            output_device = str(candidate.device)
            candidate = candidate.cpu()
            assert candidate.shape == baseline.shape
            assert torch.isfinite(candidate).all()
            reference = (baseline * 255).round().to(torch.uint8) if args.uint8 else baseline
            if args.stream:
                position = 0
                for first, frames in emitted:
                    assert first == position
                    position += len(frames)
                assert position == candidate.shape[1]
                assert torch.equal(torch.cat([x.cpu() for _, x in emitted]), reference.flatten(0, 1))
            mse = float((candidate.float() - reference.float()).square().mean())
            relative = (mse / float(reference.float().square().mean())) ** 0.5
            record = dict(
                sample=path,
                baseline_seconds=baseline_times,
                distributed_seconds=parallel_times,
                mse=mse,
                relative_rmse=relative,
                serial_repeat_mse=serial_repeat_mse,
                serial_repeat_relative_rmse=(serial_repeat_mse / float(baseline.square().mean())) ** 0.5,
                max_absolute=float((candidate.float() - reference.float()).abs().max()),
                output_dtype=str(candidate.dtype),
                output_device=output_device,
                shape=list(candidate.shape),
                dispatch=decoder.last_record,
                finalized_batches=[dict(start=start, frames=len(frames)) for start, frames in emitted],
            )
            records.append(record)
            print(json.dumps(record), flush=True)
            pixels = candidate if args.uint8 else (candidate * 255).round().to(torch.uint8)
            torch.save(pixels.flatten(0, 1), output / f"pixels-{sample['seed']}.pt")
            (output / "results.json").write_text(json.dumps(records, indent=2))
            if not args.diagnostic:
                assert torch.equal(candidate, reference), "Distributed decoder must preserve every output pixel"
        dist.barrier(group=cpu_group)
    if rank == 0:
        (output / "results.json").write_text(json.dumps(records, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
