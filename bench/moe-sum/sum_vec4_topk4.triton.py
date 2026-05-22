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
def launch_hecbench_master_moe_sum_vec4_topk4_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 49152
    v1 = 12288
    v2 = 4096
    v3 = 4
    v4 = tl.program_id(0)
    v5 = v4
    v6 = tl.arange(0, 1024)
    for v7 in range(0, 3):
        v8 = tl.full((1024,), v3, tl.int32)
        v9 = v6 * v8
        v10 = v7 * v2
        v11 = tl.full((1024,), v10, tl.int32)
        v12 = v9 + v11
        v13 = v5 * v1
        v14 = tl.full((1024,), v13, tl.int32)
        v15 = v12 + v14
        v16 = tl.expand_dims(v6, 1)
        v17 = tl.expand_dims(v16, 2)
        v18 = tl.broadcast_to(v17, (1024, 4, 4))
        v19 = tl.full((1024, 4, 4), v3, tl.int32)
        v20 = v18 * v19
        v21 = tl.arange(0, 4)
        v22 = tl.expand_dims(v21, 0)
        v23 = tl.expand_dims(v22, 2)
        v24 = tl.broadcast_to(v23, (1024, 4, 4))
        v25 = v20 + v24
        v26 = tl.expand_dims(v22, 1)
        v27 = tl.broadcast_to(v26, (1024, 4, 4))
        v28 = tl.full((1024, 4, 4), v1, tl.int32)
        v29 = v27 * v28
        v30 = v25 + v29
        v31 = tl.full((1024, 4, 4), v5, tl.int32)
        v32 = tl.full((1024, 4, 4), v0, tl.int32)
        v33 = v31 * v32
        v34 = v30 + v33
        v35 = tl.full((1024, 4, 4), v7, tl.int32)
        v36 = tl.full((1024, 4, 4), v2, tl.int32)
        v37 = v35 * v36
        v38 = v34 + v37
        v39 = arg1 + v38
        v40 = tl.load(v39)
        v41 = tl.sum(v40, axis=2)
        v42 = tl.expand_dims(v15, 1)
        v43 = tl.broadcast_to(v42, (1024, 4))
        v44 = tl.broadcast_to(v22, (1024, 4))
        v45 = v43 + v44
        v46 = arg0 + v45
        tl.store(v46, v41)

def launch_hecbench_master_moe_sum_vec4_topk4_f32(arg0, arg1, arg2, arg3):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_moe_sum_vec4_topk4_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

