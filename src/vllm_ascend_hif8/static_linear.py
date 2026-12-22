"""Fixed-scale HiF8 expert projections."""

import torch
from torch import nn

from . import native


def require_scale(scale, count, name):
    if scale.dtype != torch.float32 or scale.numel() != count:
        raise ValueError(f"{name} requires {count} FP32 offline scale values")
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError(f"{name} requires finite positive offline scales")


class StaticExpertLinear(nn.Module):
    """One local expert projection, with per-row W8 and scalar static A8."""

    def __init__(self, in_size, out_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_size, in_size, dtype=torch.uint8), requires_grad=False)
        self.weight_scale = nn.Parameter(torch.full((out_size,), torch.nan, dtype=torch.float32), requires_grad=False)
        self.input_scale = nn.Parameter(torch.full((1,), torch.nan, dtype=torch.float32), requires_grad=False)
        self.ready = False
        self.activation_quantized = True

    def validate(self):
        require_scale(self.input_scale, 1, "expert input_scale")
        require_scale(self.weight_scale, self.weight.shape[0], "expert weight_scale")
        if self.weight.dtype != torch.uint8 or not self.weight.is_contiguous():
            raise ValueError("expert weight must be contiguous physical HIF8 bytes")
        self.ready = True

    def forward(self, x):
        if not self.ready:
            raise RuntimeError("expert static scales have not been loaded and validated")
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[0]))
        if not self.activation_quantized:
            # Explicit W8 diagnostic stage. The decoded matrix is temporary;
            # W8A8 serving always takes the fixed-scale integer-byte path below.
            weight = native.scaled_decode(self.weight, self.weight_scale)
            return torch.nn.functional.linear(x, weight)
        quantized, row_scale = native.static_quant(x, self.input_scale)
        return native.soft_linear(quantized, self.weight, row_scale, self.weight_scale, output_dtype=x.dtype)


class StaticLocalExpert(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_up_proj = StaticExpertLinear(hidden, 2 * intermediate)
        self.down_proj = StaticExpertLinear(intermediate, hidden)

    def validate(self):
        self.gate_up_proj.validate()
        self.down_proj.validate()

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, -1)
        return self.down_proj(torch.nn.functional.silu(gate) * up)
