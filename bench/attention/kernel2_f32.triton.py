import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_attention_kernel2_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 0
    v1 = 256
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg3
    v5 = tl.arange(0, 256)
    v6 = tl.full((256,), v4, tl.int32)
    v7 = tl.full((256,), v3, tl.int32)
    mask0 = -v5 - v7 * 256 + v6 - 1 >= 0
    v8 = v3 * v1
    v9 = tl.full((256,), v8, tl.int32)
    v10 = v5 + v9
    v11 = arg1 + v10
    v12 = tl.load(v11, mask=mask0)
    v13 = libdevice.fast_expf(v12)
    v14 = arg0 + v0
    v15 = v14 + tl.full((256,), 0, tl.int32)
    v18 = tl.max(mask0.to(tl.int32), axis=0)
    v19 = v18 != 0
    v17 = tl.load(v14, mask=v19, other=0)
    v20 = tl.full((256,), v17, tl.float32)
    v16 = tl.where(mask0, v20, tl.full((256,), 0, tl.float32))
    v21 = libdevice.fast_dividef(v13, v16)
    v22 = arg2 + v10
    tl.store(v22, v21, mask=mask0)

def launch_hecbench_master_attention_kernel2_f32(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 255
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_attention_kernel2_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

