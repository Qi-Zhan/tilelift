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
    restore_value=["arg4"],
)
@triton.jit
def launch_hecbench_master_glu_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 256
    v2 = 0
    v3 = 2
    v4 = 1.0
    v5 = tl.program_id(0)
    v6 = v5
    v7 = arg0 * arg1
    v8 = v7 * arg2
    v9 = v8
    v10 = arg2
    v11 = arg1 * arg2
    v12 = arg1 * v3
    v13 = v12 * arg2
    v14 = v5 * v1
    v15 = tl.arange(0, 256)
    v16 = v15
    v17 = tl.full((256,), v14, tl.int32)
    v18 = v17 + v16
    v19 = v18
    v20 = tl.full((256,), v10, tl.int32)
    v21 = v19 % v20
    v22 = v21 + v20
    v23 = tl.full((256,), v2, tl.int32)
    v24 = v21 < v23
    v25 = tl.where(v24, v22, v21)
    v26 = tl.full((256,), arg2, tl.int32)
    v27 = v18 // v26
    v28 = tl.full((256,), arg1, tl.int32)
    v29 = v27 % v28
    v30 = v29 * v26
    v31 = v30
    v32 = v29 + v28
    v33 = v32 * v26
    v34 = v33
    v35 = v18 // v28
    v36 = v35 // v26
    v37 = tl.full((256,), v13, tl.int32)
    v38 = v36 * v37
    v39 = v38
    v40 = tl.full((256,), v11, tl.int32)
    v41 = v36 * v40
    v42 = v41
    v43 = v6 * v0
    v44 = tl.full((256,), v43, tl.int32)
    v45 = v15 + v44
    v46 = tl.full((256,), v9, tl.int32)
    v47 = v45 < v46
    v48 = v39 + v31
    v49 = v48 + v25
    v50 = arg3 + v49
    v51 = tl.load(v50, mask=v47)
    v52 = v39 + v34
    v53 = v52 + v25
    v54 = arg3 + v53
    v55 = tl.load(v54, mask=v47)
    v56 = -v55
    v57 = tl.exp(v56)
    v58 = tl.full((256,), v4, tl.float32)
    v59 = v57 + v58
    v60 = libdevice.fast_dividef(v58, v59)
    v61 = v51 * v60
    v62 = v42 + v31
    v63 = v62 + v25
    v64 = arg4 + v63
    tl.store(v64, v61, mask=v47)

def launch_hecbench_master_glu_f32(arg0, arg1, arg2, arg3, arg4):
    v0 = 255
    v1 = 256
    v2 = arg0 * arg1
    v3 = v2 * arg2
    v4 = v3 + v0
    v5 = v4 // v1
    v6 = int(v5)
    grid = (v6,)
    launch_hecbench_master_glu_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

