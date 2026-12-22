"""Tensor-parallel sharding and fixed-scale projection checks."""

from unittest.mock import patch

import pytest
import torch

from vllm_ascend_hif8 import static_tp_linear as runtime


@torch.inference_mode()
@pytest.mark.parametrize("kind,merged", [("row", False), ("column", False), ("column", True), ("replicated", False)])
def test_tp_global_weights_and_scales(kind, merged):
    weight = torch.arange(256 * 512).reshape(512, 256).to(torch.uint8)
    scales = torch.arange(512, dtype=torch.float32) + 1
    parts = []
    for rank in range(8):
        with patch.object(runtime, "get_tensor_model_parallel_world_size", return_value=8), \
             patch.object(runtime, "get_tensor_model_parallel_rank", return_value=rank):
            layer = runtime.StaticTPLinear(256, 512, kind=kind, merged=merged)
        if merged:
            for shard in (0, 1):
                layer.load_weight(layer.weight, weight.chunk(2)[shard], shard)
                layer.load_scale(layer.weight_scale, scales.chunk(2)[shard], shard)
        else:
            layer.load_weight(layer.weight, weight)
            layer.load_scale(layer.weight_scale, scales)
        parts.append(layer)
    if merged:
        recovered = torch.cat([torch.cat([p.weight.chunk(2)[i] for p in parts]) for i in (0, 1)])
        recovered_scales = torch.cat([torch.cat([p.weight_scale.chunk(2)[i] for p in parts]) for i in (0, 1)])
    else:
        recovered = parts[0].weight if kind == "replicated" else torch.cat([p.weight for p in parts], dim=1 if kind == "row" else 0)
        recovered_scales = torch.cat([p.weight_scale for p in parts]) if kind == "column" else parts[0].weight_scale
    torch.testing.assert_close(recovered, weight, rtol=0, atol=0)
    torch.testing.assert_close(recovered_scales, scales, rtol=0, atol=0)
