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
def launch_hecbench_master_moe_sum_topk4_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 12288
    v1 = 49152
    v2 = 12288
    v3 = 1024
    v4 = 0.0
    v5 = tl.program_id(0)
    v6 = v5
    v7 = v5.to(tl.int64)
    v8 = v7 * v1
    v9 = tl.arange(0, 1024)
    for v10 in range(0, 12):
        v11 = v10 * v3
        v12 = tl.full((1024,), v11, tl.int32)
        v13 = v9 + v12
        v14 = v13
        v15 = v14.to(tl.int64)
        v16 = tl.full((1024,), v4, tl.float32)
        v18 = v16
        for v17 in range(0, 4):
            v19 = v17
            v20 = v19 * v2
            v21 = v20.to(tl.int64)
            v22 = v8 + v21
            v23 = tl.full((1024,), v22, tl.int64)
            v24 = v23 + v15
            v25 = v24
            v26 = arg1 + v25
            v27 = tl.load(v26)
            v28 = v18 + v27
            v18 = v28
        v29 = v6 * v0
        v30 = tl.full((1024,), v29, tl.int32)
        v31 = v9 + v30
        v32 = v31 + v12
        v33 = arg0 + v32
        tl.store(v33, v18)

def launch_hecbench_master_moe_sum_topk4_f32(arg0, arg1, arg2, arg3):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_moe_sum_topk4_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

