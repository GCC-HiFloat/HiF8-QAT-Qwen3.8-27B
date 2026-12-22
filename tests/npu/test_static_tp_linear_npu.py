"""Check tensor-parallel HiF8 projections against independent NPU math."""

from unittest.mock import patch

import pytest
import torch

from vllm_ascend_hif8 import static_tp_linear as runtime


@torch.inference_mode()
def test_tp_row_sum_matches_independent_static_math():
    import os
    if os.environ.get("HIF8_RUN_NPU_TESTS") != "1":
        pytest.skip("native static GEMM requires HIF8_RUN_NPU_TESTS=1")
    import torch_npu  # noqa: F401
    from vllm_ascend_hif8.calibration import static_fake_quantize
    from vllm_ascend_hif8.codec import ASCEND_DECODE_TABLE
    from vllm_ascend_hif8.torch_codec import quantize_tensor_rows

    torch.manual_seed(314)
    x = torch.randn(4, 1024, dtype=torch.bfloat16)
    weight, scales = quantize_tensor_rows(torch.randn(256, 1024, dtype=torch.bfloat16) * 0.02)
    parts = []
    for rank in range(8):
        with patch.object(runtime, "get_tensor_model_parallel_world_size", return_value=8), \
             patch.object(runtime, "get_tensor_model_parallel_rank", return_value=rank):
            layer = runtime.StaticTPLinear(1024, 256, kind="row")
        layer.load_weight(layer.weight, weight)
        layer.load_scale(layer.weight_scale, scales)
        layer.input_scale.fill_(0.002)
        layer = layer.to("npu")
        layer.validate()
        with patch.object(runtime, "tensor_model_parallel_all_reduce", side_effect=lambda y: y), \
             patch("vllm_ascend_hif8.native.dynamic_quant", side_effect=AssertionError("dynamic A scale")):
            parts.append(layer(x.chunk(8, -1)[rank].contiguous().to("npu")).cpu().float())
    decoded = torch.tensor(ASCEND_DECODE_TABLE)[weight.long()] * scales[:, None]
    expected = torch.nn.functional.linear(static_fake_quantize(x, torch.tensor([0.002])), decoded)
    actual = torch.stack(parts).sum(0)
    nmse = (actual - expected).square().mean() / expected.square().mean()
    assert nmse < 1e-4
