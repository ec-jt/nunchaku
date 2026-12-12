"""Correctness and whole-exchange timing for same-size NCCL and IPC packets."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from ipc_transport import PullExchange, PushExchange, close_all, exchange


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--modes", default="ipc_events,ipc_parallel,ipc_posix,ipc_parallel_posix")
    a = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    control = dist.new_group(backend="gloo")
    modes = a.modes.split(",")
    results = []
    if 56 % world:
        raise ValueError("H3 requires the 56 heads to divide evenly across ranks")
    local_tokens, local_heads = (37749 + world - 1) // world, 56 // world

    def aligned(rows):
        return ((rows * 132 + 255) // 256) * 256

    for size in [256, aligned(local_tokens * local_heads), aligned(local_tokens * 3 * local_heads)]:
        source = torch.empty(world, size, dtype=torch.uint8, device="cuda")
        dest = torch.empty_like(source)
        factories = {
            "ipc": lambda: PullExchange(source),
            "ipc_events": lambda: PullExchange(source, events=True),
            "ipc_kernel": lambda: PullExchange(source, events=True, kernel=True),
            "ipc_push": lambda: PushExchange(source),
            "ipc_parallel": lambda: PullExchange(source, events=True, parallel=True),
            "ipc_posix": lambda: PullExchange(source, events=True, host_barrier="posix"),
            "ipc_runtime": lambda: PullExchange(source, events=True, host_barrier="posix", copy_method="runtime"),
            "ipc_peer": lambda: PullExchange(source, events=True, host_barrier="posix", copy_method="peer"),
            "ipc_peer_enabled": lambda: PullExchange(
                source, events=True, host_barrier="posix", copy_method="peer_enabled"
            ),
            "ipc_parallel_posix": lambda: PullExchange(source, events=True, parallel=True, host_barrier="posix"),
        }
        implementations = {mode: factories[mode]() for mode in modes if mode != "nccl"}
        for mode in modes:
            times = []
            for repeat in range(24):
                for target in range(world):
                    source[target].fill_((rank * 29 + target * 13 + repeat) % 256)
                torch.cuda.synchronize()
                dist.barrier(group=control)
                start = time.perf_counter()
                if mode == "nccl":
                    dist.all_to_all_single(dest, source)
                else:
                    dest = implementations[mode](source)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                for sender in range(world):
                    assert bool((dest[sender] == (sender * 29 + rank * 13 + repeat) % 256).all()), (
                        mode,
                        rank,
                        repeat,
                        sender,
                    )
                if repeat >= 4:
                    times.append(elapsed)
            vals = torch.tensor(times, device="cuda")
            dist.all_reduce(vals, op=dist.ReduceOp.MAX)
            record = dict(
                mode=mode,
                world=world,
                packet_bytes_per_rank=world * size,
                median_ms=statistics.median(vals.tolist()) * 1000,
                samples_seconds=vals.tolist(),
            )
            if rank == 0:
                print(json.dumps(record), flush=True)
                results.append(record)
        # Several exchanges without host-side GPU synchronization exercise
        # event generations and prevent a false pass from the timing barriers.
        for mode, implementation in implementations.items():
            checked = []
            for repeat in range(20):
                for target in range(world):
                    source[target].fill_((rank * 29 + target * 13 + repeat) % 256)
                dest = implementation(source)
                checked.append(
                    torch.stack(
                        [(dest[sender] == (sender * 29 + rank * 13 + repeat) % 256).all() for sender in range(world)]
                    )
                )
            assert bool(torch.stack(checked).all()), ("Source reused before consumers finished", mode)
            implementation.close()
    # Exceed the bounded shape cache twice and verify imported allocations are
    # released collectively before their owning producer buffers disappear.
    native = next((method for method in ("peer_enabled", "peer", "runtime") if "ipc_" + method in modes), "torch")
    os.environ["H3_IPC_PARALLEL"] = "0" if native != "torch" else "1"
    os.environ["H3_IPC_COPY"] = native
    os.environ["H3_IPC_HOST_BARRIER"] = "posix"
    for repeat in range(14):
        source = torch.empty(world, 256 * (1 + repeat % 7), dtype=torch.uint8, device="cuda")
        for target in range(world):
            source[target].fill_((rank * 29 + target * 13 + repeat) % 256)
        dest = exchange(source, events=True)
        for sender in range(world):
            assert bool((dest[sender] == (sender * 29 + rank * 13 + repeat) % 256).all())
    close_all()
    results.append(dict(mode="cache_eviction_check", world=world, exchanges=14, all_bytes_equal=True))
    if rank == 0:
        Path(a.output).write_text(json.dumps(results, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
