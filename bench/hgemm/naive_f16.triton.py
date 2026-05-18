import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hgemm_naive_f16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 32
    v1 = 0.0
    v2 = tl.program_id(0)
    v3 = v2
    v4 = tl.program_id(1)
    v5 = v4
    v6 = arg3
    v7 = arg5
    v8 = arg4
    v9 = tl.arange(0, 32)
    v10 = tl.expand_dims(v9, 1)
    v11 = tl.broadcast_to(v10, (32, 32))
    v12 = tl.expand_dims(v9, 0)
    v13 = tl.broadcast_to(v12, (32, 32))
    v14 = tl.full((32, 32), v6, tl.int32)
    v15 = tl.full((32, 32), v8, tl.int32)
    v16 = tl.full((32, 32), v5, tl.int32)
    v17 = tl.full((32, 32), v3, tl.int32)
    mask0 = (-v13 - v16 * 32 + v14 - 1 >= 0) & ( -v11 - v17 * 32 + v15 - 1 >= 0)
    v18 = tl.full((32, 32), v1, tl.float32)
    v20 = v18
    for v19 in range(0, v7):
        v21 = v5 * v0
        v22 = tl.full((32, 32), v21, tl.int32)
        v23 = v13 + v22
        v24 = tl.full((32, 32), v7, tl.int32)
        v25 = v23 * v24
        v26 = tl.full((32, 32), v19, tl.int32)
        v27 = v26 + v25
        v28 = arg0 + v27
        v29 = tl.load(v28, mask=mask0)
        v30 = v19 * v8
        v31 = tl.full((32, 32), v30, tl.int32)
        v32 = v31 + v11
        v33 = v3 * v0
        v34 = tl.full((32, 32), v33, tl.int32)
        v35 = v32 + v34
        v36 = arg1 + v35
        v37 = tl.load(v36, mask=mask0)
        v38 = v29.to(tl.float32)
        v39 = v37.to(tl.float32)
        v40 = v38 * v39
        v41 = v20 + v40
        v20 = v41
    v42 = v20.to(tl.float16)
    v43 = v3 * v0
    v44 = tl.full((32, 32), v43, tl.int32)
    v45 = v11 + v44
    v46 = v5 * v0
    v47 = tl.full((32, 32), v46, tl.int32)
    v48 = v13 + v47
    v49 = v48 * v15
    v50 = v45 + v49
    v51 = arg2 + v50
    tl.store(v51, v42, mask=mask0)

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

