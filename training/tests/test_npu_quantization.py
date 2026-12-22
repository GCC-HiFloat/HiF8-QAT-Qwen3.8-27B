import os

import pytest
import torch
from hif8_training.quantization import quantize_ste

from vllm_ascend_hif8.calibration import static_fake_quantize
from vllm_ascend_hif8.codec import ASCEND_DECODE_TABLE

pytestmark = pytest.mark.skipif(os.environ.get("HIF8_RUN_NPU_TESTS") != "1", reason="requires an idle Ascend device")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rowwise", [False, True])
def test_fused_npu_values_and_backward(dtype, rowwise):
    import torch_npu  # noqa: F401

    torch.manual_seed(51)
    source = (torch.randn(71, 129) * 10).to(dtype)
    scale = torch.linspace(0.1, 3.14, 71) if rowwise else torch.tensor([3.14])
    expected = static_fake_quantize(source, scale, group_axis=0 if rowwise else None).to(dtype)
    x = source.to("npu").requires_grad_()
    actual = quantize_ste(x, scale.to("npu"), rowwise=rowwise)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    actual.sum().backward()
    torch.testing.assert_close(x.grad.cpu(), torch.ones_like(source), atol=0, rtol=0)


def test_fused_npu_encoding_boundaries():
    import torch_npu  # noqa: F401

    values = torch.tensor(sorted({v for v in ASCEND_DECODE_TABLE if 0 <= v < float("inf")}))
    midpoints = (values[:-1] + values[1:]) / 2
    points = torch.cat([values, midpoints, torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
                        torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf")))])
    points = torch.cat([points, -points])
    scales = torch.tensor([0.5, 1.0, 3.14])
    source = points.unsqueeze(0) * scales.unsqueeze(1)
    expected = static_fake_quantize(source, scales, group_axis=0)
    actual = quantize_ste(source.to("npu"), scales.to("npu"), rowwise=True).cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("rowwise", [False, True])
def test_qdq_on_noncurrent_device_uses_its_own_stream(rowwise):
    import torch_npu  # noqa: F401

    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible Ascend devices")
    current = torch.npu.current_device()
    target = torch.device("npu", 1 if current == 0 else 0)
    torch.manual_seed(42)
    source = torch.randn(64, 5120).bfloat16()
    scale = torch.linspace(.1, 3.14, 64) if rowwise else torch.tensor([3.14])
    expected = static_fake_quantize(source, scale, group_axis=0 if rowwise else None).bfloat16()
    actual = quantize_ste(source.to(target), scale.to(target), rowwise=rowwise)
    assert torch.npu.current_device() == current
    assert actual.device == target
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
