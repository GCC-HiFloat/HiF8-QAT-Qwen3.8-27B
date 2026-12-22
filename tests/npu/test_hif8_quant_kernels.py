"""Physical-byte equivalence of vector static quantization to the CANN path."""
import os
import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get('HIF8_RUN_NPU_TESTS') != '1', reason='NPU kernel gate')


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('scale', [1., .1, 1.00390625, .00390625, 3.14, 3.1415927, 1e-12, 1e12])
@torch.inference_mode()
def test_every_input_payload(dtype, scale):
    import torch_npu  # noqa: F401
    from vllm_ascend_hif8.hif8_quant_kernels import static_quant, _reference_static_quant

    # All 65536 payloads, including signs, denormals, tie values, infinities,
    # and signaling/quiet NaNs. Compare bytes, not just decoded values.
    x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype).reshape(256, 256).to('npu')
    fixed = torch.tensor([scale], dtype=torch.float32, device='npu')
    original, old_scales = _reference_static_quant(x, fixed)
    actual, new_scales = static_quant(x, fixed)
    assert torch.equal(actual.cpu(), original.cpu())
    assert torch.equal(new_scales.cpu(), old_scales.cpu())
    assert torch.equal(fixed.cpu(), torch.tensor([scale], dtype=torch.float32))


@pytest.mark.parametrize('rows,width,heads,offset', [
    (1,4096,1,False), (4,3072,1,True), (8,192,8,True),
    (256,1536,1,False), (2048,192,8,False), (15,64,3,True), (3,17,1,True),
])
@torch.inference_mode()
def test_layouts_and_per_head_scales(rows, width, heads, offset):
    import torch_npu  # noqa: F401
    from vllm_ascend_hif8.hif8_quant_kernels import static_quant, _reference_static_quant

    gen = torch.Generator().manual_seed(479)
    x = (torch.randn(rows,width,generator=gen)*30).bfloat16().to('npu')
    fixed = torch.linspace(.001,3.14,heads,dtype=torch.float32).to('npu')
    if offset:
        storage = torch.empty(rows+1,width+64,dtype=x.dtype,device=x.device)
        view = storage[1:,32:32+width]; view.copy_(x); x = view
        storage_s = torch.empty(heads*2+1,dtype=torch.float32,device=x.device)
        view_s = storage_s[1::2]; view_s.copy_(fixed); fixed = view_s
    original, old_scales = _reference_static_quant(x, fixed)
    actual, new_scales = static_quant(x, fixed)
    assert torch.equal(actual.cpu(), original.cpu())
    assert torch.equal(new_scales.cpu(), old_scales.cpu())
