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
    restore_value=["arg6"],
)
@triton.jit
def launch_hecbench_master_cross_entropy_loss_bwd_f16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK: tl.constexpr):
    v0 = 707292
    v1 = -1
    v2 = 8732
    v3 = 8731
    v4 = 64
    v5 = 707292
    v6 = 0
    v7 = 8732
    v8 = 64
    v9 = tl.program_id(0)
    v10 = v9
    v11 = tl.program_id(1)
    v12 = v11
    v13 = v9 * v8
    v14 = v11 * v5
    v15 = tl.arange(0, 64)
    v16 = v15
    v17 = tl.full((64,), v13, tl.int32)
    v18 = v17 + v16
    v19 = v10 * v4
    v20 = tl.full((64,), v19, tl.int32)
    v21 = v15 + v20
    v22 = tl.full((64,), v3, tl.int32)
    v23 = v21 <= v22
    v24 = v12 * v2
    v25 = tl.full((64,), v24, tl.int32)
    v26 = v15 + v25
    v27 = v26 + v20
    v28 = arg3 + v27
    v29 = tl.load(v28, mask=v23)
    v30 = v29.to(tl.int32)
    v31 = tl.full((64,), v7, tl.int32)
    v32 = v30 * v31
    v33 = tl.full((64,), v14, tl.int32)
    v34 = v33 + v32
    v35 = v34 + v18
    v36 = arg5 + v27
    v37 = tl.load(v36, mask=v23)
    v38 = tl.full((64,), v6, tl.int64)
    v39 = v37 != v38
    v40 = v23 & v39
    v41 = arg1 + v27
    v42 = tl.load(v41, mask=v40)
    v43 = arg2 + v27
    v44 = tl.load(v43, mask=v40)
    v45 = v42 + v44
    v46 = -v45
    v47 = tl.full((64,), v1, tl.int1)
    v48 = v39 ^ v47
    v49 = v23 & v48
    v50 = tl.load(v41, mask=v49)
    v51 = -v50
    v52 = tl.where(v39, v46, v51)
    v53 = arg4 + v27
    v54 = tl.load(v53, mask=v23)
    v55 = v52 * v54
    v56 = v35
    v57 = arg0 + v56
    v58 = tl.load(v57, mask=v23)
    v59 = v55 * v58
    v60 = v59.to(tl.float32)
    v61 = v55.to(tl.float32)
    for v62 in range(0, 81):
        v63 = v62
        v64 = v12 * v0
        v65 = tl.full((64,), v64, tl.int32)
        v66 = v15 + v65
        v67 = v66 + v20
        v68 = v62 * v2
        v69 = tl.full((64,), v68, tl.int32)
        v70 = v67 + v69
        v71 = arg0 + v70
        v72 = tl.load(v71, mask=v23)
        v73 = v72.to(tl.float32)
        v74 = libdevice.fast_expf(v73)
        v75 = v74.to(tl.float16)
        v76 = v75.to(tl.float32)
        v77 = v76 * v60
        v78 = tl.full((64,), v63, tl.int32)
        v79 = v78 == v30
        v80 = v61 - v77
        v81 = -v77
        v82 = tl.where(v79, v80, v81)
        v83 = v82.to(tl.float16)
        v84 = arg6 + v70
        tl.store(v84, v83, mask=v23)

def launch_hecbench_master_cross_entropy_loss_bwd_f16(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    grid = (137, 128)
    launch_hecbench_master_cross_entropy_loss_bwd_f16_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

