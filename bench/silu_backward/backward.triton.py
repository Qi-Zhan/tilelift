import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_silu_backward_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 1.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg3
    v5 = tl.arange(0, 256)
    v6 = tl.full((256,), v4, tl.int32)
    v7 = tl.full((256,), v3, tl.int32)
    mask0 = -v5 - v7 * 256 + v6 - 1 >= 0
    v8 = v3 * v0
    v9 = tl.full((256,), v8, tl.int32)
    v10 = v5 + v9
    v11 = arg0 + v10
    v12 = tl.load(v11, mask=mask0)
    v13 = arg1 + v10
    v14 = tl.load(v13, mask=mask0)
    v15 = -v14
    v16 = tl.exp(v15)
    v17 = v14 * v16
    v18 = tl.full((256,), v1, tl.float32)
    v19 = v16 + v18
    v20 = libdevice.fast_dividef(v17, v19)
    v21 = v20 + v18
    v22 = libdevice.fast_dividef(v21, v19)
    v23 = v12 * v22
    v24 = arg2 + v10
    tl.store(v24, v23, mask=mask0)

def launch_hecbench_master_silu_backward(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 255
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_silu_backward_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

