"""H3 SwiGLU, smoothing and FP4 preparation in one pass.

The FC1 projection remains separate. The default retains an activated tensor
for the deterministic low-rank reduction but removes redundant preparation
passes and the discarded atomic low-rank calculation. An explicit recompute
variant removes that tensor; it proved slower in isolated measurements.
"""

import torch
import triton

from nunchaku.quantization.deltaquant_kernels import _lowrank, _residual
from nunchaku.quantization.research_fp4 import unpack_channels


def prepare(gate_up, layer, materialize=True):
    if gate_up.ndim != 2 or not gate_up.is_contiguous() or gate_up.shape[1] != 2 * layer.in_features:
        raise ValueError("Expected contiguous H3 gate/up halves")
    if layer.precision != "nvfp4" or not hasattr(layer, "stable_down"):
        raise ValueError("Fused SwiGLU requires calibrated FP4 and deterministic low rank")
    if not hasattr(layer, "fusion_smooth"):
        layer.register_buffer("fusion_smooth", unpack_channels(layer.smooth_factor).contiguous(), persistent=False)
    m, k = gate_up.shape[0], layer.in_features
    padded = triton.cdiv(m, 256) * 256
    packed = torch.empty(padded, k // 2, device=gate_up.device, dtype=torch.uint8)
    scales = torch.empty(k // 16, padded, device=gate_up.device, dtype=torch.float8_e4m3fn)
    lowrank = torch.empty(padded, layer.rank, device=gate_up.device, dtype=torch.float32)
    activated = torch.empty(m, k, device=gate_up.device, dtype=gate_up.dtype) if materialize else gate_up
    _residual[(padded // 32, k // 64)](
        gate_up, activated, layer.fusion_smooth, packed, scales, m, k, 0, 1, 1, 1, 1, 1, 1, False, True, materialize
    )
    _lowrank[(padded // 32,)](
        activated, layer.stable_down, lowrank, m, k, layer.rank, triton.next_power_of_2(layer.rank), not materialize
    )
    return packed, scales, lowrank


def forward(module, x):
    shape = x.shape
    gate_up = module.fc1(x).reshape(-1, 2 * module.fc2.in_features)
    packed, scales, lowrank = prepare(gate_up, module.fc2)
    output = torch.empty(gate_up.shape[0], module.fc2.out_features, device=x.device, dtype=x.dtype)
    return module.fc2.forward_quant(packed, scales, lowrank, output).reshape(*shape[:-1], module.fc2.out_features)
