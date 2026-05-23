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
def launch_hecbench_master_softmax_online3_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = -float("inf")
    v1 = -1
    v2 = 255
    v3 = 256
    v4 = 1
    v5 = 0.0
    v6 = 0
    v7 = tl.program_id(0)
    v8 = v7
    v9 = arg3
    v10 = tl.arange(0, 256)
    v11 = v9 < v6
    v12 = tl.where(v11, v6, v9)
    v13 = v12 + v2
    v14 = v13 // v3
    v15 = tl.full((256,), v5, tl.float32)
    v16 = tl.full((256,), v0, tl.float32)
    v18 = v15
    v19 = v16
    for v17 in range(v6, v14, v4):
        v20 = v17 * v3
        v21 = tl.full((256,), v20, tl.int32)
        v22 = v10 + v21
        v23 = tl.full((256,), v9, tl.int32)
        v24 = v22 < v23
        v25 = v8 * v9
        v26 = tl.full((256,), v25, tl.int32)
        v27 = v10 + v26
        v28 = tl.full((256,), v1, tl.int32)
        v29 = v10 * v28
        v30 = v29 + v22
        v31 = tl.full((256,), v3, tl.int32)
        v32 = v30 // v31
        v33 = v32 * v31
        v34 = v27 + v33
        v35 = arg1 + v34
        v36 = tl.load(v35, mask=v24)
        v37 = v36 > v19
        v38 = tl.where(v37, v36, v19)
        v39 = v19 - v36
        v40 = tl.exp(v39)
        v41 = v18 * v40
        v42 = tl.where(v37, v41, v18)
        v43 = v36 - v38
        v44 = tl.exp(v43)
        v45 = v42 + v44
        v46 = tl.where(v24, v45, v18)
        v47 = tl.where(v24, v38, v19)
        v18, v19 = v46, v47
    v48 = tl.max(v19, axis=0)
    v49 = tl.full((256,), v48, tl.float32)
    v50 = v19 - v49
    v51 = tl.exp(v50)
    v52 = v18 * v51
    v53 = tl.sum(v52, axis=0)
    for v54 in range(v6, v14, v4):
        v55 = v54 * v3
        v56 = tl.full((256,), v55, tl.int32)
        v57 = v10 + v56
        v58 = tl.full((256,), v9, tl.int32)
        v59 = v57 < v58
        v60 = v8 * v9
        v61 = tl.full((256,), v60, tl.int32)
        v62 = v10 + v61
        v63 = tl.full((256,), v1, tl.int32)
        v64 = v10 * v63
        v65 = v64 + v57
        v66 = tl.full((256,), v3, tl.int32)
        v67 = v65 // v66
        v68 = v67 * v66
        v69 = v62 + v68
        v70 = arg1 + v69
        v71 = tl.load(v70, mask=v59)
        v72 = v71 - v49
        v73 = tl.exp(v72)
        v74 = tl.full((256,), v53, tl.float32)
        v75 = libdevice.fast_dividef(v73, v74)
        v76 = arg0 + v69
        tl.store(v76, v75, mask=v59)

def launch_hecbench_master_softmax_online3_f32(arg0, arg1, arg2, arg3):
    v0 = int(arg2)
    grid = (v0,)
    launch_hecbench_master_softmax_online3_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

