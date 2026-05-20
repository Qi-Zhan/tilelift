import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=3),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=[],
    restore_value=["arg0", "arg1"],
)
@triton.jit
def launch_hecbench_master_rotary_f32_direct_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK: tl.constexpr):
    v0 = 256
    v1 = tl.program_id(0)
    v2 = v1
    v3 = arg6
    v4 = tl.arange(0, 256)
    v5 = v2 * v0
    v6 = tl.full((256,), v5, tl.int32)
    v7 = v4 + v6
    v8 = tl.full((256,), v3, tl.int32)
    v9 = v7 < v8
    v10 = arg2 + v7
    v11 = tl.load(v10, mask=v9)
    v12 = arg3 + v7
    v13 = tl.load(v12, mask=v9)
    v14 = arg4 + v7
    v15 = tl.load(v14, mask=v9)
    v16 = arg5 + v7
    v17 = tl.load(v16, mask=v9)
    v18 = v11 * v15
    v19 = v13 * v17
    v20 = v18 - v19
    v21 = arg0 + v7
    tl.store(v21, v20, mask=v9)
    v22 = v11 * v17
    v23 = v13 * v15
    v24 = v22 + v23
    v25 = arg1 + v7
    tl.store(v25, v24, mask=v9)

def launch_hecbench_master_rotary_f32_direct(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    v0 = 256
    v1 = 255
    v2 = arg6 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_rotary_f32_direct_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

