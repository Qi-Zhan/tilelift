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
def launch_hecbench_master_nonzero_write_indices_i64_scalar_dims_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 256
    v1 = tl.program_id(0)
    v2 = v1
    v3 = arg1
    v4 = tl.arange(0, 256)
    v5 = v2 * v0
    v6 = tl.full((256,), v5, tl.int32)
    v7 = v4 + v6
    v8 = tl.full((256,), v3, tl.int32)
    v9 = v7 < v8
    v10 = arg0 + v7
    v11 = tl.load(v10, mask=v9)
    v12 = tl.full((256,), arg3, tl.int64)
    v13 = v11 % v12
    v14 = v4 + v8
    v15 = v14 + v6
    v16 = arg0 + v15
    tl.store(v16, v13, mask=v9)
    v17 = v11 // v12
    v18 = tl.full((256,), arg2, tl.int64)
    v19 = v17 % v18
    tl.store(v10, v19, mask=v9)

def launch_hecbench_master_nonzero_write_indices_i64_scalar_dims(arg0, arg1, arg2, arg3):
    v0 = 255
    v1 = 256
    v2 = arg1 + v0
    v3 = v2 // v1
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_nonzero_write_indices_i64_scalar_dims_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

