import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_glu_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0
    v2 = 2
    v3 = 1.0
    v4 = tl.program_id(0)
    v5 = v4
    v6 = arg0 * arg1
    v7 = v6 * arg2
    v8 = v7
    v9 = arg2
    v10 = arg1 * arg2
    v11 = arg1 * v2
    v12 = v11 * arg2
    v13 = v4 * v0
    v14 = tl.arange(0, 256)
    v15 = v14
    v16 = tl.full((256,), v13, tl.int32)
    v17 = v16 + v15
    v18 = v17
    v19 = tl.full((256,), v9, tl.int32)
    v20 = v18 % v19
    v21 = v20 + v19
    v22 = tl.full((256,), v1, tl.int32)
    v23 = v20 < v22
    v24 = tl.where(v23, v21, v20)
    v25 = tl.full((256,), arg2, tl.int32)
    v26 = v17 // v25
    v27 = tl.full((256,), arg1, tl.int32)
    v28 = v26 % v27
    v29 = v28 * v25
    v30 = v29
    v31 = v28 + v27
    v32 = v31 * v25
    v33 = v32
    v34 = v17 // v27
    v35 = v34 // v25
    v36 = tl.full((256,), v12, tl.int32)
    v37 = v35 * v36
    v38 = v37
    v39 = tl.full((256,), v10, tl.int32)
    v40 = v35 * v39
    v41 = v40
    v42 = tl.full((256,), v8, tl.int32)
    v43 = tl.full((256,), v5, tl.int32)
    mask0 = -v14 - v43 * 256 + v42 - 1 >= 0
    v44 = v38 + v30
    v45 = v44 + v24
    v46 = arg3 + v45
    v47 = tl.load(v46, mask=mask0)
    v48 = v38 + v33
    v49 = v48 + v24
    v50 = arg3 + v49
    v51 = tl.load(v50, mask=mask0)
    v52 = -v51
    v53 = tl.exp(v52)
    v54 = tl.full((256,), v3, tl.float32)
    v55 = v53 + v54
    v56 = libdevice.fast_dividef(v54, v55)
    v57 = v47 * v56
    v58 = v41 + v30
    v59 = v58 + v24
    v60 = arg4 + v59
    tl.store(v60, v57, mask=mask0)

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

