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
def launch_hecbench_master_vadd_tv_elementwise_add_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 16
    v1 = 4
    v2 = 256
    v3 = 8
    v4 = tl.program_id(0)
    v5 = v4
    v6 = tl.program_id(1)
    v7 = v6
    v8 = arg4
    v9 = tl.arange(0, 32)
    v10 = tl.expand_dims(v9, 1)
    v11 = tl.broadcast_to(v10, (32, 4))
    v12 = tl.arange(0, 4)
    v13 = tl.expand_dims(v12, 0)
    v14 = tl.broadcast_to(v13, (32, 4))
    v15 = tl.arange(0, 8)
    v16 = tl.expand_dims(v15, 1)
    v17 = tl.broadcast_to(v16, (8, 4))
    v18 = tl.expand_dims(v17, 0)
    v19 = tl.expand_dims(v18, 0)
    v20 = tl.broadcast_to(v19, (32, 4, 8, 4))
    v21 = tl.expand_dims(v11, 2)
    v22 = tl.broadcast_to(v21, (32, 4, 4))
    v23 = tl.expand_dims(v22, 2)
    v24 = tl.broadcast_to(v23, (32, 4, 8, 4))
    v25 = tl.full((32, 4, 8, 4), v3, tl.int32)
    v26 = v24 * v25
    v27 = v20 + v26
    v28 = tl.full((32, 4, 8, 4), v5, tl.int32)
    v29 = tl.full((32, 4, 8, 4), v2, tl.int32)
    v30 = v28 * v29
    v31 = v27 + v30
    v32 = tl.expand_dims(v13, 0)
    v33 = tl.expand_dims(v32, 0)
    v34 = tl.broadcast_to(v33, (32, 4, 8, 4))
    v35 = tl.expand_dims(v14, 2)
    v36 = tl.broadcast_to(v35, (32, 4, 4))
    v37 = tl.expand_dims(v36, 2)
    v38 = tl.broadcast_to(v37, (32, 4, 8, 4))
    v39 = tl.full((32, 4, 8, 4), v1, tl.int32)
    v40 = v38 * v39
    v41 = v34 + v40
    v42 = tl.full((32, 4, 8, 4), v7, tl.int32)
    v43 = tl.full((32, 4, 8, 4), v0, tl.int32)
    v44 = v42 * v43
    v45 = v41 + v44
    v46 = tl.full((32, 4, 8, 4), v8, tl.int32)
    v47 = v45 * v46
    v48 = v31 + v47
    v49 = arg2 + v48
    v50 = arg0 + v48
    v51 = tl.load(v50)
    v52 = arg1 + v48
    v53 = tl.load(v52)
    v54 = v51 + v53
    tl.store(v49, v54)

def launch_hecbench_master_vadd_tv_elementwise_add(arg0, arg1, arg2, arg3, arg4):
    v0 = 16
    v1 = 256
    v2 = arg4 // v1
    v3 = arg3 // v0
    v4 = int(v2)
    v5 = int(v3)
    grid = (v4, v5)
    launch_hecbench_master_vadd_tv_elementwise_add_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

