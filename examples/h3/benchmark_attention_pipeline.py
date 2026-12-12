"""Distributed exactness, reuse and timing of head-chunk communication overlap."""

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from attention import attention_kernel
from attention_pipeline import HeadPipeline
from attention_pipeline import close_all as close_pipelines
from attention_pipeline import run
from ipc_transport import close_all
from sequence_parallel import exchange_tokens


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunks", default="4,2")
    parser.add_argument("--copy-method", default="peer_enabled")
    parser.add_argument("--schedule", choices=("per_chunk", "grouped"), default="per_chunk")
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    host = dist.new_group(backend="gloo")
    os.environ["H3_IPC_HOST_BARRIER"] = "posix"
    os.environ["H3_IPC_PARALLEL"] = "0"
    os.environ["H3_PIPELINE_SCHEDULE"] = args.schedule
    heads, dim = 56, 128
    assert heads % world == 0
    local_heads = heads // world
    records = []

    for total, reference_rows in ((513, 64), (777, 192), (37749, 0)):
        tokens = math.ceil(total / world)
        torch.manual_seed(128 + rank)
        qkv = torch.randn(tokens, 3, heads, dim, device="cuda", dtype=torch.bfloat16)
        send = qkv.reshape(tokens, 3, world, local_heads, dim).permute(2, 0, 1, 3, 4)
        pipelines = {
            chunk: HeadPipeline(send, chunk, copy_method=args.copy_method, schedule=args.schedule)
            for chunk in map(int, args.chunks.split(","))
        }
        module = SimpleNamespace(h3_attention_config=dict(backend="sol-vc", sol_end_step=6, sol_tau=1.0))
        layout = SimpleNamespace(
            segments=[
                (0, 17, "text"),
                (17, 17 + reference_rows, "ref_img"),
                (17 + reference_rows, total - 7, "video"),
                (total - 7, total, "audio"),
            ]
        )
        for step in (0, 7):
            options = dict(h3_step=step, h3_steps=8, minimax_h3_layout=layout)

            def attend(gathered, start=0, stop=local_heads):
                return attention_kernel(module, gathered[:, 0], gathered[:, 1], gathered[:, 2], options)

            def baseline():
                values = exchange_tokens(send, None, "int8_ipc_events").reshape(-1, 3, local_heads, dim)[:total]
                attended = attend(values).reshape(total, local_heads, dim)
                returned = torch.zeros(world * tokens, local_heads, dim, device="cuda", dtype=send.dtype)
                returned[:total].copy_(attended)
                return exchange_tokens(returned.reshape(world, tokens, local_heads, dim), None, "int8_ipc_events")

            reference = baseline().clone()
            variants = [("baseline", 0, baseline)]
            for chunk, pipeline in pipelines.items():
                for overlap in (False, True):
                    variants.append(
                        (
                            "overlap" if overlap else "serial_chunks",
                            chunk,
                            lambda pipeline=pipeline, overlap=overlap: pipeline(send, total, attend, overlap),
                        )
                    )
            for mode, chunk, call in variants:
                samples = []
                maximum_error = 0.0
                all_equal = True
                for repeat in range(7):
                    torch.cuda.synchronize()
                    dist.barrier(group=host)
                    start = time.perf_counter()
                    actual = call()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    all_equal &= torch.equal(actual, reference)
                    maximum_error = max(maximum_error, float((actual.float() - reference.float()).abs().max()))
                    if repeat >= 2:
                        samples.append(elapsed)
                metrics = torch.tensor([*samples, maximum_error, float(not all_equal)], device="cuda")
                dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
                values = metrics.tolist()
                record = dict(
                    mode=mode,
                    chunk_heads=chunk,
                    world=world,
                    total_tokens=total,
                    reference_rows=reference_rows,
                    step=step,
                    exact=not bool(values[-1]),
                    max_absolute_error=values[-2],
                    median_ms=statistics.median(values[:-2]) * 1000,
                    samples_seconds=values[:-2],
                    copy_method=args.copy_method,
                    schedule=args.schedule,
                )
                records.append(record)
                if rank == 0:
                    print(json.dumps(record), flush=True)
                    Path(args.output).write_text(json.dumps(records, indent=2))
                assert record["exact"], record
            if total < 1000:
                checks = []
                pipeline = next(iter(pipelines.values()))
                for generation in range(20):
                    qkv.add_(0.001 * (generation + 1))
                    expected = baseline()
                    actual = pipeline(send, total, attend, True)
                    checks.append((actual == expected).all())
                assert bool(torch.stack(checks).all()), "Asynchronous head-pipeline reuse changed output"
        for pipeline in pipelines.values():
            pipeline.close()
    # Three packet shapes exceed the two-shape pipeline cache. The identity
    # attention fixture keeps every modality row while testing release/reuse.
    for tokens in (13, 17, 19, 13):
        torch.manual_seed(730 + rank)
        send = torch.randn(world, tokens, 3, local_heads, dim, device="cuda", dtype=torch.bfloat16)
        result = run(send, world * tokens - 1, lambda value, start, stop: value[:, 0], overlap=True)
        assert bool(torch.isfinite(result).all())
    close_pipelines()
    close_all()
    records.append(
        dict(mode="asynchronous_reuse_and_eviction", generations_per_reference_case=20, cache_shapes=3, passed=True)
    )
    if rank == 0:
        Path(args.output).write_text(json.dumps(records, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
