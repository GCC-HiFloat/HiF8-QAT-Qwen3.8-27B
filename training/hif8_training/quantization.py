"""Exact HiFloat8 fake quantization and a documented identity STE.

The forward uses the repository's saturating codec, NOT E4M3/E5M2. GEMMs,
parameters and gradients remain floating point. This is QAT, not an FP8
training speedup. Chunking bounds the temporary integer/FP32 lookup storage.
"""

from __future__ import annotations

import os

import torch

from vllm_ascend_hif8.calibration import static_fake_quantize


@torch.no_grad()
def fake_quantize(x: torch.Tensor, scale: torch.Tensor, *, rowwise: bool = False) -> torch.Tensor:
    if x.ndim == 0:
        raise ValueError("HiF8 requires a non-scalar input")
    if scale.dtype != torch.float32:
        raise ValueError("HiF8 scales must remain FP32")
    if rowwise and (x.ndim != 2 or scale.numel() != x.shape[0]):
        raise ValueError("rowwise quantization requires a matrix and one scale per row")
    if not rowwise and scale.numel() != 1:
        raise ValueError("activation quantization requires one scalar")
    if x.device.type == "npu" and os.environ.get("HIF8_QAT_FUSED", "1") == "1":
        from .kernels import npu_fake_quantize
        return npu_fake_quantize(x, scale, rowwise=rowwise)
    source = x.contiguous()
    output = torch.empty_like(source)
    # A row scale applies to the first dimension of a matrix (weights or
    # selected embedding rows); activation quantization uses one scalar.
    if rowwise:
        if x.ndim != 2 or scale.numel() != x.shape[0]:
            raise ValueError("rowwise quantization requires a matrix and one scale per row")
        block = max(1, 262144 // max(1, x.shape[1]))
        for start in range(0, x.shape[0], block):
            output[start:start + block] = static_fake_quantize(
                source[start:start + block], scale[start:start + block], group_axis=0
            ).to(x.dtype)
    else:
        if scale.numel() != 1:
            raise ValueError("activation quantization requires one scalar")
        flat, target = source.view(-1), output.view(-1)
        for start in range(0, flat.numel(), 262144):
            target[start:start + 262144] = static_fake_quantize(flat[start:start + 262144], scale).to(x.dtype)
    return output


class _HiF8STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, rowwise):
        return fake_quantize(x, scale, rowwise=rowwise)

    @staticmethod
    def backward(ctx, grad_output):
        # Identity straight-through estimator, including finite saturation.
        # Scales are observer state, not differentiable parameters.
        return grad_output, None, None


def quantize_ste(x: torch.Tensor, scale: torch.Tensor, *, rowwise: bool = False) -> torch.Tensor:
    return _HiF8STE.apply(x, scale, rowwise)


def merged_weight(weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scaling: float) -> torch.Tensor:
    """Shared training/export contract: FP32 delta/addition, then base dtype.

    Disabling autocast is essential: otherwise adapter merging during export
    and the effective weight seen by QAT can have different rounding.
    """
    with torch.autocast(device_type=weight.device.type, enabled=False):
        # FSDP keeps FP32 adapter masters but casts them to the parameter
        # compute dtype in forward. Apply that same cast during export.
        a_compute = a.to(weight.dtype).float()
        b_compute = b.to(weight.dtype).float()
        return (weight.float() + (b_compute @ a_compute) * scaling).to(weight.dtype)


@torch.no_grad()
def weight_scales(weight: torch.Tensor) -> torch.Tensor:
    output = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    for start in range(0, weight.shape[0], 1024):
        output[start:start + 1024] = weight[start:start + 1024].float().abs().amax(dim=1).clamp_min(1e-12)
    return output
