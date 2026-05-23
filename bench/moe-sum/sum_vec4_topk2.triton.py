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
def launch_hecbench_master_moe_sum_vec4_topk2_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = 2
    v1 = 24576
    v2 = 4096
    v3 = 12288
    v4 = 4
    v5 = 0.0
    v6 = tl.program_id(0)
    v7 = v6
    v8 = tl.arange(0, 1024)
    for v9 in range(0, 3):
        v10 = tl.full((1024,), v4, tl.int32)
        v11 = v8 * v10
        v12 = v7 * v3
        v13 = tl.full((1024,), v12, tl.int32)
        v14 = v11 + v13
        v15 = v9 * v2
        v16 = tl.full((1024,), v15, tl.int32)
        v17 = v14 + v16
        v18 = tl.expand_dims(v8, 1)
        v19 = tl.expand_dims(v18, 2)
        v20 = tl.broadcast_to(v19, (1024, 4, 4))
        v21 = tl.full((1024, 4, 4), v4, tl.int32)
        v22 = v20 * v21
        v23 = tl.arange(0, 4)
        v24 = tl.expand_dims(v23, 0)
        v25 = tl.expand_dims(v24, 2)
        v26 = tl.broadcast_to(v25, (1024, 4, 4))
        v27 = v22 + v26
        v28 = tl.expand_dims(v24, 1)
        v29 = tl.broadcast_to(v28, (1024, 4, 4))
        v30 = tl.full((1024, 4, 4), v3, tl.int32)
        v31 = v29 * v30
        v32 = v27 + v31
        v33 = tl.full((1024, 4, 4), v7, tl.int32)
        v34 = tl.full((1024, 4, 4), v1, tl.int32)
        v35 = v33 * v34
        v36 = v32 + v35
        v37 = tl.full((1024, 4, 4), v9, tl.int32)
        v38 = tl.full((1024, 4, 4), v2, tl.int32)
        v39 = v37 * v38
        v40 = v36 + v39
        v41 = arg1 + v40
        v42 = tl.full((1024, 4, 4), v0, tl.int32)
        v43 = v29 < v42
        v44 = tl.full((1024, 4, 4), v5, tl.float32)
        v45 = tl.load(v41, mask=v43, other=v44)
        v46 = tl.where(v43, v45, v44)
        v47 = tl.sum(v46, axis=2)
        v48 = tl.expand_dims(v17, 1)
        v49 = tl.broadcast_to(v48, (1024, 4))
        v50 = tl.broadcast_to(v24, (1024, 4))
        v51 = v49 + v50
        v52 = arg0 + v51
        tl.store(v52, v47)

def launch_hecbench_master_moe_sum_vec4_topk2_f32(arg0, arg1, arg2, arg3):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_moe_sum_vec4_topk2_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

