"""Run with torchrun: verify token/head exchange and padding against BF16."""

import argparse
import json
import math
import os
import sys
import types

import torch
import torch.distributed as dist
from sequence_parallel import parallel_attention


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", required=True)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    sys.path.insert(0, args.comfy)
    import comfy.ops
    from comfy.ldm.minimax.model import Attention, rope_rotation_table

    torch.set_num_threads(4)
    torch.manual_seed(7)
    module = Attention(256, 56, 128, 1e-5, dtype=torch.bfloat16, device="cpu", operations=comfy.ops.manual_cast)
    for name, param in module.named_parameters():
        if "norm" in name:
            param.fill_(1)
        else:
            param.normal_(0, 0.03)
    x = torch.randn(137, 256, dtype=torch.bfloat16).cuda()
    angles = torch.randn(137, 48)
    rope = rope_rotation_table(torch.cat([angles, angles], -1).cuda(), x.dtype)
    module.cuda().eval().requires_grad_(False)
    expected = module(x, rope_freqs=rope)
    world, rank = dist.get_world_size(), dist.get_rank()
    chunk = math.ceil(len(x) / world)
    start, end = rank * chunk, min((rank + 1) * chunk, len(x))
    local = torch.zeros(chunk, 256, device=x.device, dtype=x.dtype)
    local[: end - start] = x[start:end]
    local_rope = torch.cat([rope[:, start:end], rope[:, -1:].expand(-1, chunk - (end - start), -1, -1, -1, -1)], 1)
    module.forward = types.MethodType(parallel_attention, module)
    actual_local = module(local, rope_freqs=local_rope, transformer_options={"h3_sp_tokens": len(x)})
    actual = torch.empty(chunk * world, 256, device=x.device, dtype=x.dtype)
    dist.all_gather_into_tensor(actual, actual_local.contiguous())
    relative = (actual[: len(x)].float() - expected.float()).norm() / expected.float().norm()
    if rank == 0:
        print(
            json.dumps(
                {
                    "world_size": world,
                    "tokens": len(x),
                    "padding": chunk * world - len(x),
                    "relative_rmse": relative.item(),
                }
            ),
            flush=True,
        )
    assert relative < 0.012, relative.item()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
