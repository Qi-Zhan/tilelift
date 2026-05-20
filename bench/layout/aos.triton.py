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
def launch_hecbench_master_layout_aos_i32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 4096
    v1 = 64
    v2 = 0
    v3 = tl.program_id(0)
    v4 = v3
    v5 = v4 * v1
    v6 = tl.arange(0, 64)
    v7 = tl.full((64,), v5, tl.int32)
    v8 = v6 + v7
    v9 = tl.full((64,), v2, tl.int32)
    v11 = v9
    for v10 in range(0, 4096, 256):
        v12 = tl.arange(0, 256)
        v13 = tl.full((256,), v10, tl.int32)
        v14 = v12 + v13
        v15 = tl.expand_dims(v14, 1)
        v16 = tl.broadcast_to(v15, (256, 64))
        v17 = tl.expand_dims(v8, 0)
        v18 = tl.broadcast_to(v17, (256, 64))
        v19 = tl.full((256, 64), v0, tl.int32)
        v20 = v18 * v19
        v21 = v20 + v16
        v22 = arg0 + v21
        v23 = tl.load(v22)
        v24 = tl.sum(v23, axis=0)
        v25 = v11 + v24
        v11 = v25
    v26 = arg1 + v8
    tl.store(v26, v11)

def launch_hecbench_master_layout_aos_i32(arg0, arg1, arg2, arg3, arg4):
    v0 = 64
    v1 = arg2 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_layout_aos_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

