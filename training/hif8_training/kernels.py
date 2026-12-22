"""Fused vector Q/DQ for QAT; the GEMM still runs in BF16/FP32."""

import torch
import triton
import triton.language as tl

from vllm_ascend_hif8.codec import ASCEND_DECODE_TABLE
from vllm_ascend_hif8.tablegen import _static_signed_encode_lut

_TABLES = {}


@triton.jit
def _qdq(x, scale, table, output, count: tl.constexpr, width: tl.constexpr,
         ROWWISE: tl.constexpr, BLOCK: tl.constexpr):
    lookup = tl.load(table + tl.arange(0, 8192))
    for base in range(tl.program_id(0) * BLOCK, count, tl.num_programs(0) * BLOCK):
        offset = base + tl.arange(0, BLOCK)
        valid = offset < count
        value = tl.load(x + offset, valid, 0).to(tl.float32)
        index = offset // width if ROWWISE else tl.full((BLOCK,), 0, tl.int32)
        fixed = tl.load(scale + index, valid, 1.)
        normalized = value / fixed
        bits = normalized.to(tl.int32, bitcast=True)
        decoded = tl.gather(lookup, (bits >> 19) & 8191, 0).to(tl.float32)
        result = decoded * fixed
        result = tl.where(normalized != normalized, normalized, result)  # noqa: PLR0124 -- Triton NaN test
        tl.store(output + offset, result, valid)


@torch.no_grad()
def npu_fake_quantize(x, scale, *, rowwise=False):
    source = x.contiguous()
    fixed = scale.reshape(-1).contiguous()
    key = str(source.device)
    # Triton selects the CURRENT device/stream, unlike torch ops which dispatch
    # from their tensors. Layer dispatch may place x on a different NPU without
    # changing the process's current device. Guard both the device and stream.
    with torch.npu.device(source.device):
        if key not in _TABLES:
            _TABLES[key] = torch.tensor([ASCEND_DECODE_TABLE[i] for i in _static_signed_encode_lut()],
                                       dtype=torch.float32, device=source.device)
        output = torch.empty_like(source)
        if source.numel():
            _qdq[(min(48, triton.cdiv(source.numel(), 2048)),)](
                source, fixed, _TABLES[key], output, source.numel(), source.shape[-1], rowwise, 2048,
                enable_fp_fusion=False)
    return output
