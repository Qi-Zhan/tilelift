import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_qkv_add_bias_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0
    v2 = 256
    v3 = 2304
    v4 = tl.program_id(0)
    v5 = v4
    v6 = v4 * v2
    v7 = tl.arange(0, 256)
    v8 = v7
    v9 = tl.full((256,), v6, tl.int32)
    v10 = v9 + v8
    v11 = v10
    v12 = tl.full((256,), v3, tl.int32)
    v13 = v11 % v12
    v14 = v13 + v12
    v15 = tl.full((256,), v1, tl.int32)
    v16 = v13 < v15
    v17 = tl.where(v16, v14, v13)
    v18 = tl.full((256,), v5, tl.int32)
    mask0 = -v7 - v18 * 256 + 9437183 >= 0
    v19 = arg1 + v17
    v20 = tl.load(v19, mask=mask0)
    v21 = v5 * v0
    v22 = tl.full((256,), v21, tl.int32)
    v23 = v7 + v22
    v24 = arg0 + v23
    v25 = tl.load(v24, mask=mask0)
    v26 = v25 + v20
    tl.store(v24, v26, mask=mask0)

def launch_hecbench_master_qkv_add_bias_f32(arg0, arg1, arg2, arg3, arg4):
    grid = (36864,)
    launch_hecbench_master_qkv_add_bias_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

