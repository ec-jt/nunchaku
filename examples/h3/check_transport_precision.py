"""Distributed lossless/mixed packet parity, reuse and precision-cache isolation."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from attention_pipeline import close_all, run
from transport_precision import pack, unpack


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    world = dist.get_world_size()
    os.environ.update(
        H3_PIPELINE_SCHEDULE="grouped", H3_HEAD_CHUNK="4", H3_OVERLAP_COPY="peer_enabled", H3_RETURN_FUSION="1"
    )
    records = []

    def exchange(value, precision):
        rounded = unpack(pack(value, precision), value.shape, value.dtype, precision).contiguous()
        out = torch.empty_like(rounded)
        dist.all_to_all_single(out, rounded)
        return out

    retained = []
    for cache_size in (2, 1):
        os.environ["H3_HEAD_PIPELINE_CACHE_SIZE"] = str(cache_size)
        for total in (513, 777):
            tokens = math.ceil(total / world)
            heads = 56 // world
            torch.manual_seed(477 + rank)
            base = torch.randn(tokens, 3, world, heads, 128, device="cuda", dtype=torch.bfloat16)
            send = base.permute(2, 0, 1, 3, 4)
            for forward, returned in [("int8", "int8"), ("bf16", "bf16"), ("bf16", "int8"), ("int8", "bf16")]:
                os.environ["H3_QKV_PACKET_PRECISION"] = forward
                os.environ["H3_RETURN_PACKET_PRECISION"] = returned

                def attend(v, start, stop):
                    return v[:, 0] * 0.5 + v[:, 2] * 0.5

                saved = []
                for iteration in range(4):
                    base.add_(0.017)
                    gathered = exchange(send, forward).reshape(-1, 3, heads, 128)[:total]
                    attended = attend(gathered, 0, heads)
                    padded = attended.new_zeros(world * tokens, heads, 128)
                    padded[:total] = attended
                    expected = exchange(padded.reshape(world, tokens, heads, 128), returned)
                    actual = run(send, total, attend, overlap=iteration != 0)
                    assert torch.equal(actual, expected), (total, forward, returned, iteration)
                    saved.append((actual, expected.clone()))
                    retained.append((actual, expected.clone()))
                assert all(torch.equal(x, y) for x, y in saved), "Retained output lifetime changed"
                records.append(
                    dict(cache_size=cache_size, total=total, forward=forward, returned=returned, repeats=4, exact=True)
                )
    close_all()
    assert all(torch.equal(x, y) for x, y in retained), "Cache eviction changed retained outputs"
    dist.barrier()
    if rank == 0:
        Path(a.output).write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps({"cases": len(records), "passed": True}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
