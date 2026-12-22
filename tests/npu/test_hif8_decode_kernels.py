"""Exhaustive byte and strided-layout parity for the experimental decoder."""
import os
import pytest
import torch

pytestmark=pytest.mark.skipif(os.environ.get('HIF8_RUN_NPU_TESTS')!='1',reason='NPU kernel gate')


@pytest.mark.parametrize('width,rows,strided',[(1,256,False),(17,256,True),(64,257,False),
    (128,515,True),(192,4097,False),(256,256,False),(512,6957,False),(192,83484,False)])
@torch.inference_mode()
def test_scaled_decode_all_bytes_and_layouts(width,rows,strided):
    import torch_npu  # noqa: F401
    from vllm_ascend_hif8 import native
    from vllm_ascend_hif8.codec import ASCEND_DECODE_TABLE
    from vllm_ascend_hif8.hif8_decode_kernels import scaled_decode

    # Every physical byte, including canonical NaN and signed infinities.
    data=(torch.arange(rows*width,dtype=torch.int64)%256).to(torch.uint8).reshape(rows,width)
    scale_values=torch.tensor([1.,.1,1.00390625,.00390625,3.1415927,1e-12,1e12],dtype=torch.float32)
    scales=scale_values[torch.arange(rows)%len(scale_values)]
    reference=(torch.tensor(ASCEND_DECODE_TABLE,dtype=torch.float32)[data.long()]*scales[:,None]).to(torch.bfloat16)
    x=data.to('npu');s=scales.to('npu')
    if strided:
        storage=torch.empty(rows+1,width*2+3,dtype=torch.uint8,device='npu')
        view=storage[1:,1:1+2*width:2];view.copy_(x);x=view
        scale_storage=torch.empty(rows*2+1,dtype=torch.float32,device='npu')
        view_s=scale_storage[1::2];view_s.copy_(s);s=view_s
    original=native.scaled_decode(x,s).cpu()
    actual=scaled_decode(x,s).cpu()
    # Compare payload bits too; ordinary assert_close ignores NaN payloads.
    assert torch.equal(actual.view(torch.int16),original.view(torch.int16))
    finite=~torch.isnan(reference)
    assert torch.equal(actual[finite].view(torch.int16),reference[finite].view(torch.int16))
