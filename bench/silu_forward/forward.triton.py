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
    restore_value=["arg1"],
)
@triton.jit
def launch_hecbench_master_silu_forward_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 1.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg2
    v5 = tl.arange(0, 256)
    v6 = v3 * v0
    v7 = tl.full((256,), v6, tl.int32)
    v8 = v5 + v7
    v9 = tl.full((256,), v4, tl.int32)
    v10 = v8 < v9
    v11 = arg0 + v8
    v12 = tl.load(v11, mask=v10)
    v13 = -v12
    v14 = tl.exp(v13)
    v15 = tl.full((256,), v1, tl.float32)
    v16 = v14 + v15
    v17 = libdevice.fast_dividef(v12, v16)
    v18 = arg1 + v8
    tl.store(v18, v17, mask=v10)

def launch_hecbench_master_silu_forward(arg0, arg1, arg2):
    v0 = 256
    v1 = 255
    v2 = arg2 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_silu_forward_kernel[grid](arg0, arg1, arg2, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

