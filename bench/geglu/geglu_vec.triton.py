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
def launch_hecbench_master_geglu_vec_f32_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 5120
    v1 = 2
    v2 = 2560
    v3 = 1280
    v4 = 8
    v5 = 1.0
    v6 = 0.707106769
    v7 = 0.5
    v8 = tl.program_id(0)
    v9 = v8
    v10 = tl.arange(0, 160)
    v11 = tl.expand_dims(v10, 1)
    v12 = tl.broadcast_to(v11, (160, 2))
    v13 = tl.expand_dims(v12, 1)
    v14 = tl.broadcast_to(v13, (160, 8, 2))
    v15 = tl.full((160, 8, 2), v4, tl.int32)
    v16 = v14 * v15
    v17 = tl.arange(0, 8)
    v18 = tl.expand_dims(v17, 1)
    v19 = tl.broadcast_to(v18, (8, 2))
    v20 = tl.expand_dims(v19, 0)
    v21 = tl.broadcast_to(v20, (160, 8, 2))
    v22 = v16 + v21
    v23 = tl.arange(0, 2)
    v24 = tl.expand_dims(v23, 0)
    v25 = tl.expand_dims(v24, 0)
    v26 = tl.broadcast_to(v25, (160, 8, 2))
    v27 = tl.full((160, 8, 2), v3, tl.int32)
    v28 = v26 * v27
    v29 = v22 + v28
    v30 = tl.full((160, 8, 2), v9, tl.int32)
    v31 = tl.full((160, 8, 2), v2, tl.int32)
    v32 = v30 * v31
    v33 = v29 + v32
    v34 = arg0 + v33
    v35 = v21 + v16
    v36 = v35 + v28
    v37 = v36 + v32
    v38 = tl.full((160, 8, 2), v1, tl.int32)
    v39 = v30 // v38
    v40 = tl.full((160, 8, 2), v0, tl.int32)
    v41 = v39 * v40
    v42 = v37 + v41
    v43 = arg1 + v42
    v44 = tl.load(v43)
    v45 = v42 + v40
    v46 = arg1 + v45
    v47 = tl.load(v46)
    v48 = tl.full((160, 8, 2), v7, tl.float32)
    v49 = v47 * v48
    v50 = tl.full((160, 8, 2), v6, tl.float32)
    v51 = v47 * v50
    v52 = libdevice.erf(v51)
    v53 = tl.full((160, 8, 2), v5, tl.float32)
    v54 = v52 + v53
    v55 = v49 * v54
    v56 = v44 * v55
    tl.store(v34, v56)

def launch_hecbench_master_geglu_vec_f32(arg0, arg1, arg2):
    v0 = 2
    v1 = arg2 * v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_geglu_vec_f32_kernel[grid](arg0, arg1, arg2, BLOCK=128)

