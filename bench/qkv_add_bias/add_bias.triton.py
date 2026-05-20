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
    v2 = 0
    v3 = 256
    v4 = 2304
    v5 = tl.program_id(0)
    v6 = v5
    v7 = v5 * v3
    v8 = tl.arange(0, 256)
    v9 = v8
    v10 = tl.full((256,), v7, tl.int32)
    v11 = v10 + v9
    v12 = v11
    v13 = tl.full((256,), v4, tl.int32)
    v14 = v12 % v13
    v15 = v14 + v13
    v16 = tl.full((256,), v2, tl.int32)
    v17 = v14 < v16
    v18 = tl.where(v17, v15, v14)
    v19 = v6 * v1
    v20 = tl.full((256,), v19, tl.int32)
    v21 = v8 + v20
    v22 = tl.full((256,), v0, tl.int32)
    v23 = v21 <= v22
    v24 = arg1 + v18
    v25 = tl.load(v24, mask=v23)
    v26 = arg0 + v21
    v27 = tl.load(v26, mask=v23)
    v28 = v27 + v25
    tl.store(v26, v28, mask=v23)

def launch_hecbench_master_qkv_add_bias_f32(arg0, arg1, arg2, arg3, arg4):
    grid = (36864,)
    launch_hecbench_master_qkv_add_bias_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

