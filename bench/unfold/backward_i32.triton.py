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
    restore_value=["arg0"],
)
@triton.jit
def launch_hecbench_master_unfold_backward_i32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 64
    v1 = 256
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg3
    v5 = tl.arange(0, 64)
    for v6 in range(0, 4):
        v7 = v3 * v1
        v8 = tl.full((64,), v7, tl.int32)
        v9 = v5 + v8
        v10 = v6 * v0
        v11 = tl.full((64,), v10, tl.int32)
        v12 = v9 + v11
        v13 = tl.full((64,), v4, tl.int32)
        v14 = v12 < v13
        v15 = arg1 + v12
        v16 = tl.load(v15, mask=v14)
        v17 = arg0 + v12
        v18 = tl.load(v17, mask=v14)
        v19 = v18 + v16
        tl.store(v17, v19, mask=v14)

def launch_hecbench_master_unfold_backward_i32(arg0, arg1, arg2, arg3):
    v0 = 255
    v1 = 256
    v2 = arg3 + v0
    v3 = v2 // v1
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_unfold_backward_i32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

