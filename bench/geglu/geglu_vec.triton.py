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
    v1 = 5
    v2 = 2
    v3 = 2048
    v4 = 1024
    v5 = 8
    v6 = 1.0
    v7 = 0.707106769
    v8 = 0.5
    v9 = tl.program_id(0)
    v10 = v9
    v11 = tl.arange(0, 128)
    v12 = tl.expand_dims(v11, 1)
    v13 = tl.broadcast_to(v12, (128, 2))
    v14 = tl.expand_dims(v13, 1)
    v15 = tl.broadcast_to(v14, (128, 8, 2))
    v16 = tl.full((128, 8, 2), v5, tl.int32)
    v17 = v15 * v16
    v18 = tl.arange(0, 2)
    v19 = tl.expand_dims(v18, 0)
    v20 = tl.expand_dims(v19, 0)
    v21 = tl.broadcast_to(v20, (128, 8, 2))
    v22 = tl.full((128, 8, 2), v4, tl.int32)
    v23 = v21 * v22
    v24 = v17 + v23
    v25 = tl.arange(0, 8)
    v26 = tl.expand_dims(v25, 1)
    v27 = tl.broadcast_to(v26, (8, 2))
    v28 = tl.expand_dims(v27, 0)
    v29 = tl.broadcast_to(v28, (128, 8, 2))
    v30 = v24 + v29
    v31 = tl.full((128, 8, 2), v10, tl.int32)
    v32 = tl.full((128, 8, 2), v3, tl.int32)
    v33 = v31 * v32
    v34 = v30 + v33
    v35 = arg0 + v34
    v36 = v29 + v17
    v37 = v36 + v23
    v38 = v37 + v33
    v39 = tl.full((128, 8, 2), v2, tl.int32)
    v40 = v31 * v39
    v41 = v21 + v40
    v42 = tl.full((128, 8, 2), v1, tl.int32)
    v43 = v41 // v42
    v44 = tl.full((128, 8, 2), v0, tl.int32)
    v45 = v43 * v44
    v46 = v38 + v45
    v47 = arg1 + v46
    v48 = tl.load(v47)
    v49 = v46 + v44
    v50 = arg1 + v49
    v51 = tl.load(v50)
    v52 = tl.full((128, 8, 2), v8, tl.float32)
    v53 = v51 * v52
    v54 = tl.full((128, 8, 2), v7, tl.float32)
    v55 = v51 * v54
    v56 = libdevice.erf(v55)
    v57 = tl.full((128, 8, 2), v6, tl.float32)
    v58 = v56 + v57
    v59 = v53 * v58
    v60 = v48 * v59
    tl.store(v35, v60)

def launch_hecbench_master_geglu_vec_f32(arg0, arg1, arg2):
    v0 = 2
    v1 = 5
    v2 = arg2 * v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_geglu_vec_f32_kernel[grid](arg0, arg1, arg2, BLOCK=128)

