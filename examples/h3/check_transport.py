"""Check distributed byte/scale routing against quantization after BF16 exchange."""

import json
import os

import torch
import torch.distributed as dist
from sequence_parallel import exchange_tokens


@torch.inference_mode()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=device)
    world = dist.get_world_size()
    torch.manual_seed(17 + dist.get_rank())
    for shape in ((world, 33, 3, 7, 128), (world, 33, 7, 128)):
        source = torch.randn(shape, device=device, dtype=torch.bfloat16) * (rank + 1) * 1000
        source[:, 0].zero_()
        reference = exchange_tokens(source, None)
        scale = reference.float().abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127
        expected = ((reference.float() / scale).round().clamp(-127, 127) * scale).to(reference.dtype)
        separate = exchange_tokens(source, None, "int8")
        combined = exchange_tokens(source, None, "int8_packed")
        assert torch.equal(separate, expected), "Separate transfer misrouted data or scales"
        assert torch.equal(combined, expected), "Combined transfer changed values or rank routing"
        assert torch.isfinite(combined).all()
    if dist.get_rank() == 0:
        print(json.dumps({"world_size": world, "cases": 2, "int8_packed_matches_separate_and_reference": True}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
