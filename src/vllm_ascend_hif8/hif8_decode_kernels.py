"""Vectorized HiFloat8 decode with fixed per-row scales.

The byte mapping comes from codec.decode_ascend_bf16_bits_arithmetic. Decode
and scaling remain FP32, with explicit BF16 round-to-nearest-even bits. No
attention reduction, static scale, weight, or cache layout is changed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_values(code, scale):
    mag=code & 127
    group=mag>>3
    small_exp=tl.where(group==1,0,tl.where(group==2,1,tl.where(group==3,-1,
        tl.where(group==4,2,tl.where(group==5,3,tl.where(group==6,-2,-3))))))
    exponent=119-((mag-112)>>1)
    exponent=tl.where(mag<111,135+((mag-96)>>1),exponent)
    exponent=tl.where(mag<96,123-((mag-80)>>2),exponent)
    exponent=tl.where(mag<80,131+((mag-64)>>2),exponent)
    exponent=tl.where(mag<64,127+small_exp,exponent)
    exponent=tl.where(mag<8,104+mag,exponent).to(tl.int32)
    fraction=tl.where(mag<8,0,tl.where(mag<64,(mag&7)<<4,
        tl.where(mag<96,(mag&3)<<5,(mag&1)<<6)))
    bits=((code&128)<<8)|(exponent<<7)|fraction
    bits=tl.where(mag==0,0,bits)
    bits=tl.where(mag==111,((code&128)<<8)|0x7f80,bits)
    bits=tl.where(code==128,0x7fc0,bits)
    value=(bits.to(tl.int32)<<16).to(tl.float32,bitcast=True)
    product=value*scale
    fp32_bits=product.to(tl.int32,bitcast=True)
    rounded=(fp32_bits+0x7fff+((fp32_bits>>16)&1))>>16
    rounded=tl.where(code==128,0x7fc0,rounded).to(tl.int16)
    result=rounded.to(tl.bfloat16,bitcast=True)
    return result


@triton.jit(do_not_specialize=['rows'])
def _scaled_decode_rows(data, scales, output, rows, width: tl.constexpr,
                        row_stride: tl.constexpr, ROW_BLOCK: tl.constexpr, COL_BLOCK: tl.constexpr):
    for base in range(tl.program_id(0)*ROW_BLOCK,rows,tl.num_programs(0)*ROW_BLOCK):
        row=base+tl.arange(0,ROW_BLOCK)
        col=tl.arange(0,COL_BLOCK)
        valid=(row[:,None]<rows)&(col[None,:]<width)
        code=tl.load(data+row[:,None]*row_stride+col[None,:],valid,0).to(tl.int32)
        scale=tl.load(scales+row,row<rows,1.0)
        result=_decode_values(code,scale[:,None])
        tl.store(output+row[:,None]*width+col[None,:],result,valid)


@triton.jit(do_not_specialize=['count'])
def _scaled_decode_flat(data, scales, output, count, width: tl.constexpr,
                        row_stride: tl.constexpr, col_stride: tl.constexpr,
                        scale_stride: tl.constexpr, BLOCK: tl.constexpr):
    for base in range(tl.program_id(0)*BLOCK,count,tl.num_programs(0)*BLOCK):
        i=base+tl.arange(0,BLOCK)
        valid=i<count
        row=i//width
        code=tl.load(data+row*row_stride+(i%width)*col_stride,valid,0).to(tl.int32)
        scale=tl.load(scales+row*scale_stride,valid,1.0)
        result=_decode_values(code,scale)
        tl.store(output+i,result,valid)


def scaled_decode(data, scales):
    """Decode [rows,width] bytes with one existing FP32 scale per row.

    Positive finite scales are an existing checkpoint contract; do not derive
    or validate their values with a device-to-host reduction during inference.
    Noncontiguous inputs and nonzero storage offsets are supported directly.
    """
    if data.ndim!=2 or data.dtype!=torch.uint8 or data.shape[1]<=0:
        raise ValueError('Expected uint8 data with shape [rows,width], width > 0')
    if scales.ndim!=1 or scales.dtype!=torch.float32 or scales.numel()!=data.shape[0]:
        raise ValueError('Expected one FP32 scale per input row')
    if data.device.type!='npu' or scales.device!=data.device:
        raise ValueError('Data and scales must be on the same NPU')
    output=torch.empty(data.shape,dtype=torch.bfloat16,device=data.device)
    count=data.numel()
    if count:
        if data.is_contiguous() and scales.is_contiguous() and data.shape[1]%32==0:
            row_block=4 if data.shape[1]<=256 else 2
            _scaled_decode_rows[(min(48,triton.cdiv(data.shape[0],row_block)),)](
                data,scales,output,data.shape[0],data.shape[1],data.stride(0),ROW_BLOCK=row_block,
                COL_BLOCK=triton.next_power_of_2(data.shape[1]),enable_fp_fusion=False)
        else:
            # Flat output tiles avoid overlapping unaligned DMA stores between
            # cores. Keep arbitrary strides on the independently checked path.
            _scaled_decode_flat[(min(48,triton.cdiv(count,1024)),)](
                data,scales,output,count,data.shape[1],data.stride(0),data.stride(1),
                scales.stride(0),BLOCK=1024,enable_fp_fusion=False)
    return output
