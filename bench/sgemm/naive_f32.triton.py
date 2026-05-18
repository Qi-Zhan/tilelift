import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_sgemm_naive_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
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
        v28 = tl.full((1024,), v26, tl.int32)
        v29 = tl.full((1024,), v6, tl.int32)
        v30 = v19 * v29
        v31 = v28 + v30
        v32 = arg0 + v31
        v33 = arg3
        v34 = tl.full((1024,), v33, tl.int32)
        v35 = tl.full((1024,), v16, tl.int32)
        v36 = tl.full((1024,), v10, tl.int32)
        mask0 = (-v15 - v35 * 32 + v34 - 1 >= 0) & ( -v9 - v36 * 32 + v21 - 1 >= 0)
        v37 = tl.load(v32, mask=mask0)
        v38 = v26 * v20
        v39 = tl.full((1024,), v38, tl.int32)
        v40 = v39 + v9
        v41 = v40 + v12
        v42 = arg1 + v41
        v43 = tl.load(v42, mask=mask0)
        v44 = v37 * v43
        v45 = v27 + v44
        v27 = v45
    v46 = arg3
    v47 = tl.full((1024,), v46, tl.int32)
    v48 = tl.full((1024,), v16, tl.int32)
    v49 = tl.full((1024,), v10, tl.int32)
    mask1 = (-v15 - v48 * 32 + v47 - 1 >= 0) & ( -v9 - v49 * 32 + v21 - 1 >= 0)
    tl.store(v24, v27, mask=mask1)

def launch_sgemm_naive_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 32
    v1 = 31
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_sgemm_naive_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

