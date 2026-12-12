"""Exact-byte hidden-state all-gather comparison, including asynchronous reuse."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from ipc_transport import PullExchange


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--copy-methods", default="torch")
    a = p.parse_args()
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    control = dist.new_group(backend="gloo")
    records = []
    for size in [514, ((37749 + world - 1) // world) * 5376 * 2]:
        source = torch.empty(1, size, device="cuda", dtype=torch.uint8)
        output = torch.empty(world, size, device="cuda", dtype=torch.uint8)
        peers = {
            "ipc" if method == "torch" else "ipc_" + method: PullExchange(
                source, events=True, host_barrier="posix", gather=True, copy_method=method
            )
            for method in a.copy_methods.split(",")
        }
        for mode in ("nccl", *peers):
            timings = []
            for repeat in range(16):
                source.fill_((rank * 29 + repeat * 11) % 256)
                torch.cuda.synchronize()
                dist.barrier(group=control)
                begin = time.perf_counter()
                if mode == "nccl":
                    dist.all_gather_into_tensor(output, source)
                else:
                    output = peers[mode](source)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                assert all(bool((output[i] == (i * 29 + repeat * 11) % 256).all()) for i in range(world))
                if repeat >= 4:
                    timings.append(elapsed)
            samples = torch.tensor(timings, device="cuda")
            dist.all_reduce(samples, op=dist.ReduceOp.MAX)
            row = dict(
                mode=mode,
                local_bytes=size,
                output_bytes=size * world,
                median_ms=statistics.median(samples.tolist()) * 1000,
            )
            records.append(row)
            if rank == 0:
                print(json.dumps(row), flush=True)
        for mode, peer in peers.items():
            checks = []
            for repeat in range(20):
                source.fill_((rank * 29 + repeat * 11) % 256)
                output = peer(source)
                checks.append(torch.stack([(output[i] == (i * 29 + repeat * 11) % 256).all() for i in range(world)]))
            assert bool(torch.stack(checks).all()), (mode, "Gather buffer reuse corrupted a consumer")
            peer.close()
    if rank == 0:
        Path(a.output).write_text(json.dumps(records, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
