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
    v0 = 12288
    v1 = 4096
    v2 = 4
    v3 = 12288
    v4 = 3072
    v5 = 1024
    v6 = 4
    v7 = 0.0
    v8 = tl.program_id(0)
    v9 = v8
    v10 = v8.to(tl.int64)
    v11 = v10 * v3
    v12 = tl.arange(0, 1024)
    for v13 in range(0, 3):
        v14 = v13 * v5
        v15 = tl.full((1024,), v14, tl.int32)
        v16 = v12 + v15
        v17 = v16
        v18 = v17.to(tl.int64)
        v19 = tl.full((1024,), v7, tl.float32)
        v20 = tl.full((1024,), v2, tl.int32)
        v21 = v12 * v20
        v22 = v13 * v1
        v23 = tl.full((1024,), v22, tl.int32)
        v24 = v21 + v23
        v25 = v9 * v0
        v26 = tl.full((1024,), v25, tl.int32)
        v27 = v24 + v26
        v28 = tl.expand_dims(v19, 1)
        v29 = tl.broadcast_to(v28, (1024, 4))
        v31 = v29
        for v30 in range(0, 4):
            v32 = v30
            v33 = v32 * v4
            v34 = v33.to(tl.int64)
            v35 = v11 + v34
            v36 = tl.full((1024,), v35, tl.int64)
            v37 = v36 + v18
            v38 = tl.full((1024,), v6, tl.int64)
            v39 = v37 * v38
            v40 = v39
            v41 = tl.expand_dims(v40, 1)
            v42 = tl.broadcast_to(v41, (1024, 4))
            v43 = tl.arange(0, 4)
            v44 = tl.expand_dims(v43, 0)
            v45 = tl.broadcast_to(v44, (1024, 4))
            v46 = v42 + v45
            v47 = arg1 + v46
            v48 = tl.load(v47)
            v49 = v31 + v48
            v31 = v49
        v50 = tl.expand_dims(v27, 1)
        v51 = tl.broadcast_to(v50, (1024, 4))
        v52 = tl.arange(0, 4)
        v53 = tl.expand_dims(v52, 0)
        v54 = tl.broadcast_to(v53, (1024, 4))
        v55 = v51 + v54
        v56 = arg0 + v55
        tl.store(v56, v31)

def launch_hecbench_master_moe_sum_vec4_topk4_f32(arg0, arg1, arg2, arg3):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_moe_sum_vec4_topk4_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

