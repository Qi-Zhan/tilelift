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
    restore_value=["arg2"],
)
@triton.jit
def launch_hecbench_master_relu_grad_impl1_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 512
    v1 = 0.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = v3 * v0
    v5 = tl.arange(0, 512)
    v6 = tl.full((512,), v4, tl.int32)
    v7 = v5 + v6
    v8 = arg2 + v7
    v9 = arg1 + v7
    v10 = arg3
    v11 = tl.full((512,), v10, tl.int32)
    v12 = v7 < v11
    v13 = tl.load(v9, mask=v12)
    v14 = tl.full((512,), v1, tl.float16)
    v15 = v13 > v14
    v16 = arg0 + v7
    v17 = tl.load(v16, mask=v12)
    v18 = tl.where(v15, v17, v14)
    tl.store(v8, v18, mask=v12)

def launch_hecbench_master_relu_grad_impl1(arg0, arg1, arg2, arg3):
    v0 = 1
    v1 = 2
    v2 = 255
    v3 = 256
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = v5 + v2
    v7 = v6 // v3
    v8 = int(v7)
    grid = (v8,)
    launch_hecbench_master_relu_grad_impl1_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

