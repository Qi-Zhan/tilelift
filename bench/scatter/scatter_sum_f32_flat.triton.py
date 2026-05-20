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
def launch_hecbench_master_scatter_sum_f32_flat_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 256
    v2 = tl.program_id(0)
    v3 = v2
    v4 = arg6
    v5 = arg3 * arg4
    v6 = arg4
    v7 = v2 * v1
    v8 = tl.arange(0, 256)
    v9 = v8
    v10 = tl.full((256,), v7, tl.int32)
    v11 = v10 + v9
    v12 = tl.full((256,), v5, tl.int32)
    v13 = v11 // v12
    v14 = tl.full((256,), arg4, tl.int32)
    v15 = v11 % v14
    v16 = v3 * v0
    v17 = tl.full((256,), v16, tl.int32)
    v18 = v8 + v17
    v19 = tl.full((256,), v4, tl.int32)
    v20 = v18 < v19
    v21 = arg1 + v18
    v22 = tl.load(v21, mask=v20)
    v23 = tl.full((256,), arg5, tl.int32)
    v24 = v13 * v23
    v25 = v24 * v14
    v26 = v25
    v27 = tl.full((256,), v6, tl.int64)
    v28 = v22 * v27
    v29 = v28
    v30 = v15
    v31 = v30 + v29
    v32 = v31 + v26
    v33 = arg0 + v18
    v34 = tl.load(v33, mask=v20)
    v35 = arg2 + v32
    v36 = tl.atomic_add(v35, v34, sem="relaxed", mask=v20)

def launch_hecbench_master_scatter_sum_f32_flat(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    v0 = 256
    v1 = 255
    v2 = arg6 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_scatter_sum_f32_flat_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

