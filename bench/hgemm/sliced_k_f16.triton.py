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
def launch_hgemm_sliced_k_f16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 0.0
    v1 = -32
    v2 = 32
    v3 = 31
    v4 = 32
    v5 = tl.program_id(0)
    v6 = v5
    v7 = tl.program_id(1)
    v8 = v7
    v9 = arg4
    v10 = arg5 + v3
    v11 = v10 // v4
    v12 = v11
    v13 = tl.arange(0, 32)
    v14 = tl.expand_dims(v13, 1)
    v15 = tl.broadcast_to(v14, (32, 32))
    v16 = tl.expand_dims(v13, 0)
    v17 = tl.broadcast_to(v16, (32, 32))
    v18 = tl.full((32, 32), v2, tl.int32)
    v19 = tl.full((32, 32), v0, tl.float32)
    v21 = v19
    for v20 in range(0, v12):
        v22 = tl.full((32, 32), v6, tl.int32)
        v23 = v22 * v18
        v24 = v15 + v23
        v25 = tl.full((32, 32), v20, tl.int32)
        v26 = v25 * v18
        v27 = v17 + v26
        v28 = tl.full((32, 32), v9, tl.int32)
        v29 = v27 * v28
        v30 = v24 + v29
        v31 = arg1 + v30
        v32 = tl.load(v31)
        v33 = v15 + v26
        v34 = tl.full((32, 32), v8, tl.int32)
        v35 = v34 * v18
        v36 = v17 + v35
        v37 = arg5
        v38 = tl.full((32, 32), v37, tl.int32)
        v39 = v36 * v38
        v40 = v33 + v39
        v41 = arg0 + v40
        v42 = tl.load(v41)
        v43 = tl.dot(v32, v42, v21, input_precision="ieee")
        v21 = v43
    v44 = v21.to(tl.float16)
    v45 = v6 * v2
    v46 = tl.full((32, 32), v45, tl.int32)
    v47 = v15 + v46
    v48 = v15 // v18
    v49 = tl.full((32, 32), v1, tl.int32)
    v50 = v48 * v49
    v51 = v47 + v50
    v52 = v8 * v2
    v53 = tl.full((32, 32), v52, tl.int32)
    v54 = v17 + v53
    v55 = v54 + v48
    v56 = tl.full((32, 32), v9, tl.int32)
    v57 = v55 * v56
    v58 = v51 + v57
    v59 = arg2 + v58
    tl.store(v59, v44)

def launch_hgemm_sliced_k_f16(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 32
    v1 = 31
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_hgemm_sliced_k_f16_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

