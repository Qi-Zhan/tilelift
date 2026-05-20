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
def launch_hecbench_master_concat_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK: tl.constexpr):
    v0 = 256
    v1 = -1
    v2 = 256
    v3 = 0
    v4 = tl.program_id(0)
    v5 = v4
    v6 = arg3 * arg4
    v7 = arg5 + arg6
    v8 = v6 * v7
    v9 = v8
    v10 = arg4
    v11 = v4 * v2
    v12 = tl.arange(0, 256)
    v13 = v12
    v14 = tl.full((256,), v11, tl.int32)
    v15 = v14 + v13
    v16 = v15
    v17 = tl.full((256,), arg4, tl.int32)
    v18 = v15 // v17
    v19 = tl.full((256,), v7, tl.int32)
    v20 = v18 % v19
    v21 = tl.full((256,), arg5, tl.int32)
    v22 = v20 < v21
    v23 = v20 - v21
    v24 = tl.where(v22, v20, v23)
    v25 = v24 * v17
    v26 = v25
    v27 = tl.full((256,), arg6, tl.int32)
    v28 = tl.where(v22, v21, v27)
    v29 = v18 // v19
    v30 = v29 * v28
    v31 = v30 * v17
    v32 = v31
    v33 = v5 * v0
    v34 = tl.full((256,), v33, tl.int32)
    v35 = v12 + v34
    v36 = tl.full((256,), v9, tl.int32)
    v37 = v35 < v36
    v38 = v37 & v22
    v39 = v32 + v26
    v40 = tl.full((256,), v10, tl.int32)
    v41 = v16 % v40
    v42 = tl.full((256,), v3, tl.int32)
    v43 = v41 < v42
    v44 = v41 + v40
    v45 = tl.where(v43, v44, v41)
    v46 = v39 + v45
    v47 = arg0 + v46
    v48 = tl.load(v47, mask=v38)
    v49 = tl.full((256,), v1, tl.int1)
    v50 = v22 ^ v49
    v51 = v37 & v50
    v52 = arg1 + v46
    v53 = tl.load(v52, mask=v51)
    v54 = tl.where(v22, v48, v53)
    v55 = arg2 + v35
    tl.store(v55, v54, mask=v37)

def launch_hecbench_master_concat_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    v0 = 255
    v1 = 256
    v2 = arg3 * arg4
    v3 = arg5 + arg6
    v4 = v2 * v3
    v5 = v4 + v0
    v6 = v5 // v1
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_concat_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

