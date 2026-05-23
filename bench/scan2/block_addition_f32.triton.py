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
def launch_hecbench_master_scan2_block_addition_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 256
    v1 = tl.program_id(0)
    v2 = v1
    v3 = arg0 + v2
    v4 = tl.load(v3)
    v5 = tl.arange(0, 256)
    v6 = v2 * v0
    v7 = tl.full((256,), v6, tl.int32)
    v8 = v5 + v7
    v9 = arg1 + v8
    v10 = tl.load(v9)
    v11 = tl.full((256,), v4, tl.float32)
    v12 = v10 + v11
    tl.store(v9, v12)

def launch_hecbench_master_scan2_block_addition_f32(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = arg2 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_scan2_block_addition_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

