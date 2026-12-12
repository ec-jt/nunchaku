"""Correctness and whole-exchange timing for same-size NCCL and IPC packets."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from ipc_transport import PullExchange, close_all, exchange


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    results = []
    for size in [256, 34883584 // 8, 104648704 // 8]:
        source = torch.empty(world, size, dtype=torch.uint8, device="cuda")
        dest = torch.empty_like(source)
        pull = PullExchange(source)
        event_pull = PullExchange(source, events=True)
        for mode in ["nccl", "ipc", "ipc_events"]:
            times = []
            for repeat in range(24):
                for target in range(world):
                    source[target].fill_((rank * 29 + target * 13 + repeat) % 256)
                torch.cuda.synchronize()
                dist.barrier(group=pull.cpu)
                start = time.perf_counter()
                if mode == "nccl":
                    dist.all_to_all_single(dest, source)
                else:
                    dest = event_pull(source) if mode == "ipc_events" else pull(source)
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
        checked = []
        for repeat in range(20):
            for target in range(world):
                source[target].fill_((rank * 29 + target * 13 + repeat) % 256)
            dest = event_pull(source)
            checked.append(
                torch.stack(
                    [(dest[sender] == (sender * 29 + rank * 13 + repeat) % 256).all() for sender in range(world)]
                )
            )
        assert bool(torch.stack(checked).all()), "Event exchange reused a source before consumers finished"
        event_pull.close()
        pull.close()
    # Exceed the bounded shape cache twice and verify imported allocations are
    # released collectively before their owning producer buffers disappear.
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
