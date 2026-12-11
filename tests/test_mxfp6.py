"""Native arithmetic, padding, stream ordering and checkpoint checks on SM120."""

import pytest
import torch

from nunchaku.ops import mxfp6 as ops
from nunchaku.quantization.mxfp6 import MXFP6Linear, convert_linear, reference_quantize, shard_linear

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="SM120 required"
)


@pytest.mark.parametrize("m,k", [(1, 128), (129, 256), (256, 5376)])
def test_quantizer_and_padding(m, k):
    torch.manual_seed(15)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x[0, :32] = 0
    x[:, 32:64] *= 65536
    q, s = ops.quantize(x)
    actual = ops.decode(q, s, k)
    torch.testing.assert_close(actual[:m], reference_quantize(x), rtol=0, atol=0)
    assert not actual[m:].count_nonzero()


def test_rounding_boundaries():
    levels = torch.cat(
        (torch.arange(8) / 8, 1 + torch.arange(8) / 8, 2 * (1 + torch.arange(8) / 8), 4 * (1 + torch.arange(8) / 8))
    )
    vals = torch.cat((levels, (levels[:-1] + levels[1:]) / 2))
    x = torch.zeros(len(vals) * 2, 128, device="cuda", dtype=torch.float32)
    x[:, ::32] = 7.5  # Keep scale = 1, including at all midpoint ties.
    x[:, 1] = torch.cat((vals, -vals)).cuda()
    q, s = ops.quantize(x)
    torch.testing.assert_close(ops.decode(q, s, 128)[: len(x)], reference_quantize(x), rtol=0, atol=0)


@pytest.mark.parametrize("variant", [0, 1])
def test_native_gemm(variant):
    torch.manual_seed(9)
    x = torch.randn(257, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16)
    a, sa = ops.quantize(x)
    b, sb = ops.quantize(w)
    expected = (reference_quantize(x) @ reference_quantize(w).T).bfloat16()
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
        y = ops.gemm(a, sa, b, sb, 512, variant)
    torch.cuda.synchronize()
    torch.testing.assert_close(y[: len(x)], expected, rtol=0, atol=0)
    assert not y[len(x) :].count_nonzero()
    again = ops.gemm(a, sa, b, sb, 512, variant)
    torch.testing.assert_close(again, y, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 32])
def test_smoothing_svd_and_round_trip(rank):
    torch.manual_seed(17)
    x = torch.randn(129, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(256, device="cuda", dtype=torch.bfloat16)
    layer, metrics = convert_linear(w, bias, x.abs().amax(0), rank=rank)
    actual = layer(x)
    residual = ops.decode(layer.qweight, layer.wscales, 256)
    expected = (reference_quantize(x.float() / layer.smooth.float()) @ residual.T).bfloat16()
    if rank:
        expected += torch.nn.functional.linear(torch.nn.functional.linear(x, layer.down), layer.up)
    expected += bias
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.125)
    restored = MXFP6Linear(256, 256, rank=rank, bias=True, device="cuda")
    restored.load_state_dict(layer.state_dict())
    torch.testing.assert_close(restored(x), actual, rtol=0, atol=0)
    assert metrics["relative_weight_rmse"] < 0.1


def test_packed_tp_shards_preserve_values():
    torch.manual_seed(18)
    x = torch.randn(129, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    layer, _ = convert_linear(w, activation_max=x.abs().amax(0))
    decoded = ops.decode(layer.qweight, layer.wscales, 512)
    outputs = torch.cat((torch.arange(128), torch.arange(256, 384)))
    inputs = torch.arange(256, 512)
    col = shard_linear(layer, outputs=outputs)
    row = shard_linear(layer, inputs=inputs)
    torch.testing.assert_close(ops.decode(col.qweight, col.wscales, 512), decoded[outputs.cuda()], rtol=0, atol=0)
    torch.testing.assert_close(ops.decode(row.qweight, row.wscales, 256), decoded[:, inputs.cuda()], rtol=0, atol=0)
    torch.testing.assert_close(col(x), layer(x)[:, outputs.cuda()], rtol=0, atol=0)
    first = shard_linear(layer, inputs=torch.arange(256))
    actual = first(x[:, :256].contiguous()) + row(x[:, 256:].contiguous())
    assert (actual.float() - layer(x).float()).norm() / layer(x).float().norm() < 0.004


def test_tp_rejects_split_scale_groups():
    layer = MXFP6Linear(256, 256, device="cuda")
    with pytest.raises(ValueError, match="aligned scale groups"):
        shard_linear(layer, inputs=torch.arange(1, 129))
