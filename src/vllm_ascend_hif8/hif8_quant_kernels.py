"""Opt-in vector static quantization with the existing saturating byte table.

The aligned CANN kernel multiplies FP32 values by a rounded FP32 reciprocal,
then indexes the signed table with the high 13 bits. Keep that exact path;
neither scales nor rounding rules are inferred from the current activation.
Unsupported layouts use the original native implementation.
"""
import torch
import triton
import triton.language as tl

from . import native
from .tablegen import _static_signed_encode_lut

_reference_static_quant = native.static_quant
_tables = {}


@triton.jit(do_not_specialize=['rows'])
def _static_quant(x, scales, inverses, table, output, row_scales, rows,
                  width: tl.constexpr, row_stride: tl.constexpr,
                  scale_count: tl.constexpr, scale_stride: tl.constexpr,
                  BLOCK: tl.constexpr):
    count = rows * width
    lookup = tl.load(table + tl.arange(0, 8192))
    for base in range(tl.program_id(0) * BLOCK, count, tl.num_programs(0) * BLOCK):
        offsets = base + tl.arange(0, BLOCK)
        row = offsets // width
        valid = offsets < count
        values = tl.load(x + row * row_stride + offsets % width, valid, 0).to(tl.float32)
        inverse = tl.load(inverses + row % scale_count, valid, 1.)
        normalized = values * inverse
        indices = (normalized.to(tl.int32, bitcast=True) >> 19) & 8191
        encoded = tl.gather(lookup, indices, 0)
        tl.store(output + offsets, encoded, valid)
    # One program owns the contiguous scale buffer, avoiding overlapping
    # sub-32-byte DMA writes from neighboring cores. It also removes the
    # strided-scale clone required by the native GEMM wrapper.
    if tl.program_id(0) == 0:
        for base in range(0, rows, 128):
            row = base + tl.arange(0, 128)
            fixed = tl.load(scales + (row % scale_count) * scale_stride, row < rows, 1.)
            tl.store(row_scales + row, fixed, row < rows)


def static_quant(x, fixed_scale):
    if (x.device.type != 'npu' or x.ndim != 2
            or x.dtype not in (torch.bfloat16, torch.float16)
            or x.shape[1] <= 0 or x.shape[1] % 32 or x.stride(1) != 1
            or fixed_scale.device != x.device or fixed_scale.dtype != torch.float32
            or fixed_scale.ndim != 1 or fixed_scale.numel() == 0
            or x.shape[0] % fixed_scale.numel()):
        return _reference_static_quant(x, fixed_scale)
    output = torch.empty(x.shape, device=x.device, dtype=torch.uint8)
    row_scales = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    if x.numel():
        key = str(x.device)
        if key not in _tables:
            # Ascend's local gather accepts FP16; all byte values are exact.
            _tables[key] = torch.tensor(_static_signed_encode_lut(), dtype=torch.float16, device=x.device)
        # CANN's reciprocal preserves native scalar rounding here. The pinned
        # Triton precise_divf differs by one ULP for e.g. scale=FP32(3.14),
        # which can cross an encoding tie. No amax/reduction is involved.
        inverses = fixed_scale.reciprocal()
        _static_quant[(min(48, triton.cdiv(x.numel(), 1024)),)](
            x, fixed_scale, inverses, _tables[key], output, row_scales, x.shape[0], x.shape[1], x.stride(0),
            fixed_scale.numel(), fixed_scale.stride(0), BLOCK=1024, enable_fp_fusion=False)
    return output, row_scales
