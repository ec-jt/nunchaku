"""Isolate the selected SP8 clip's exact packed all-to-all/all-gather sizes."""

import argparse
import functools
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--tokens", type=int, default=37749)
    p.add_argument("--hidden", type=int, default=5376)
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    world = dist.get_world_size()
    if world != 8:
        raise ValueError("This diagnostic matches SP8")
    chunk, heads, dim = math.ceil(args.tokens / world), 7, 128
    rows = {}
    for name, copies in (("qkv", 3), ("output", 1), ("final_gather", 0)):
        if copies:
            per_peer = math.ceil(chunk * copies * heads * (dim + 4) / 256) * 256
            send = torch.full((world, per_peer), rank, device="cuda", dtype=torch.uint8)
            received = torch.empty_like(send)

            call = functools.partial(dist.all_to_all_single, received, send)

        else:
            send = torch.full((chunk, args.hidden), rank, device="cuda", dtype=torch.bfloat16)
            received = torch.empty((world * chunk, args.hidden), device="cuda", dtype=torch.bfloat16)

            call = functools.partial(dist.all_gather_into_tensor, received, send)

        for _ in range(5):
            call()
        timings = []
        for _ in range(5):
            dist.barrier()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(10):
                call()
            torch.cuda.synchronize()
            elapsed = torch.tensor((time.perf_counter() - started) / 10, device="cuda", dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            timings.append(elapsed.item())
        expected = torch.arange(world, device="cuda", dtype=received.dtype)
        check = received.reshape(world, -1)
        if not (check == expected[:, None]).all():
            raise RuntimeError("Collective data validation failed")
        rows[name] = dict(
            median_seconds=statistics.median(timings),
            all_seconds=timings,
            input_bytes=send.numel() * send.element_size(),
            output_bytes=received.numel() * received.element_size(),
        )
        del call, send, received, check
    rows["clip_collective_seconds_extrapolated"] = (
        400 * (rows["qkv"]["median_seconds"] + rows["output"]["median_seconds"])
        + 8 * rows["final_gather"]["median_seconds"]
    )
    rows["nccl"] = {k: v for k, v in os.environ.items() if k.startswith("NCCL_")}
    rows["shape"] = dict(tokens=args.tokens, chunk=chunk, hidden=args.hidden, head_dim=dim, local_heads=heads)
    if rank == 0:
        Path(args.output).write_text(json.dumps(rows, indent=2))
        print(json.dumps(rows), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
