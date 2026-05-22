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
def launch_hgemm_naive_f16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 5
    v1 = 31
    v2 = 32
    v3 = 0.0
    v4 = tl.program_id(0)
    v5 = tl.program_id(1)
    v6 = arg5
    v7 = tl.arange(0, 1024)
    v8 = tl.full((1024,), v1, tl.int32)
    v9 = v7 & v8
    v10 = v4
    v11 = v10 * v2
    v12 = tl.full((1024,), v11, tl.int32)
    v13 = v9 + v12
    v14 = tl.full((1024,), v0, tl.int32)
    v15 = v7 >> v14
    v16 = v5
    v17 = v16 * v2
    v18 = tl.full((1024,), v17, tl.int32)
    v19 = v15 + v18
    v20 = arg4
    v21 = tl.full((1024,), v20, tl.int32)
    v22 = v19 * v21
    v23 = v13 + v22
    v24 = arg2 + v23
    v25 = tl.full((1024,), v3, tl.float32)
    v27 = v25
    for v26 in range(0, v6):
        v28 = arg3
        v29 = tl.full((1024,), v28, tl.int32)
        v30 = v19 < v29
        v31 = v13 < v21
        v32 = v30 & v31
        v33 = tl.full((1024,), v26, tl.int32)
        v34 = tl.full((1024,), v6, tl.int32)
        v35 = v19 * v34
        v36 = v33 + v35
        v37 = arg0 + v36
        v38 = tl.load(v37, mask=v32)
        v39 = v38.to(tl.float32)
        v40 = v26 * v20
        v41 = tl.full((1024,), v40, tl.int32)
        v42 = v41 + v9
        v43 = v42 + v12
        v44 = arg1 + v43
        v45 = tl.load(v44, mask=v32)
        v46 = v45.to(tl.float32)
        v47 = v39 * v46
        v48 = v27 + v47
        v49 = tl.where(v32, v48, v27)
        v27 = v49
    v50 = v27.to(tl.float16)
    v51 = arg3
    v52 = tl.full((1024,), v51, tl.int32)
    v53 = v19 < v52
    v54 = v13 < v21
    v55 = v53 & v54
    tl.store(v24, v50, mask=v55)

def launch_hgemm_naive_f16(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 32
    v1 = 31
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_hgemm_naive_f16_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

