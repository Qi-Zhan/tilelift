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
def launch_hecbench_master_vadd_vectorized_f16_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 2048
    v1 = tl.program_id(0)
    v2 = v1
    v3 = v2 * v0
    v4 = tl.arange(0, 2048)
    v5 = tl.full((2048,), v3, tl.int32)
    v6 = v4 + v5
    v7 = arg2 + v6
    v8 = arg0 + v6
    v9 = arg3
    v10 = tl.full((2048,), v9, tl.int32)
    v11 = v6 < v10
    v12 = tl.load(v8, mask=v11)
    v13 = arg1 + v6
    v14 = tl.load(v13, mask=v11)
    v15 = v12 + v14
    tl.store(v7, v15, mask=v11)

def launch_hecbench_master_vadd_vectorized_f16(arg0, arg1, arg2, arg3):
    v0 = 2048
    v1 = 2047
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_vadd_vectorized_f16_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

