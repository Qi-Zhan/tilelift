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
def launch_hecbench_master_qkv_add_bias_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 9437183
    v1 = 256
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
    v14 = v5 * v1
    v15 = tl.full((256,), v14, tl.int32)
    v16 = v7 + v15
    v17 = tl.full((256,), v0, tl.int32)
    v18 = v16 <= v17
    v19 = arg1 + v13
    v20 = tl.load(v19, mask=v18)
    v21 = arg0 + v16
    v22 = tl.load(v21, mask=v18)
    v23 = v22 + v20
    tl.store(v21, v23, mask=v18)

def launch_hecbench_master_qkv_add_bias_f32(arg0, arg1, arg2, arg3, arg4):
    grid = (36864,)
    launch_hecbench_master_qkv_add_bias_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

