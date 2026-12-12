"""Fixed-order stabilizer correctness and repeatability, including padded rows."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
from calibrated_runtime import CalibratedLinear

from nunchaku.quantization.research_fp4 import pack_lowrank_activation
from nunchaku.quantization.svdq_fp4 import convert_linear


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [17, 529])
@torch.inference_mode()
def test_fixed_order_lowrank(dtype, rows):
    torch.manual_seed(71)
    base = convert_linear(torch.randn(384, 512, device="cuda", dtype=dtype) * 0.03, rank=32, keep_reference=True)
    stable = CalibratedLinear(512, 384, rank=32, bias=False, precision="nvfp4", torch_dtype=dtype, device="cuda")
    stable.load_state_dict(base.layer.state_dict())
    stable.wtscale = base.layer.wtscale
    stable.register_buffer("stable_down", base.reference["down"].contiguous(), persistent=False)
    x = torch.randn(rows, 512, device="cuda", dtype=dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quant = [stable.quantize(x) for _ in range(3)]
        out = [stable(x) for _ in range(3)]
        expected = pack_lowrank_activation(F.linear(x.float(), base.reference["down"].float()), quant[0][2].shape[0])
    torch.cuda.synchronize()
    for values in quant[1:]:
        for actual, original in zip(values, quant[0]):
            assert torch.equal(actual.view(torch.uint8), original.view(torch.uint8))
    assert torch.equal(out[0], out[1]) and torch.equal(out[0], out[2])
    torch.testing.assert_close(quant[0][2], expected, atol=1e-5, rtol=2e-4)
