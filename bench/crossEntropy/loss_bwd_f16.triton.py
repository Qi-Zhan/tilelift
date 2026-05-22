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
    v26 = v21 + v25
    v27 = arg3 + v26
    v28 = tl.load(v27, mask=v23)
    v29 = v28.to(tl.int32)
    v30 = tl.full((64,), v7, tl.int32)
    v31 = v29 * v30
    v32 = tl.full((64,), v14, tl.int32)
    v33 = v32 + v31
    v34 = v33 + v18
    v35 = arg5 + v26
    v36 = tl.load(v35, mask=v23)
    v37 = tl.full((64,), v6, tl.int64)
    v38 = v36 != v37
    v39 = v23 & v38
    v40 = arg1 + v26
    v41 = tl.load(v40, mask=v39)
    v42 = arg2 + v26
    v43 = tl.load(v42, mask=v39)
    v44 = v41 + v43
    v45 = -v44
    v46 = tl.full((64,), v1, tl.int1)
    v47 = v38 ^ v46
    v48 = v23 & v47
    v49 = tl.load(v40, mask=v48)
    v50 = -v49
    v51 = tl.where(v38, v45, v50)
    v52 = arg4 + v26
    v53 = tl.load(v52, mask=v23)
    v54 = v51 * v53
    v55 = v34
    v56 = arg0 + v55
    v57 = tl.load(v56, mask=v23)
    v58 = v54 * v57
    v59 = v58.to(tl.float32)
    v60 = v54.to(tl.float32)
    for v61 in range(0, 81):
        v62 = v61
        v63 = v61 * v2
        v64 = tl.full((64,), v63, tl.int32)
        v65 = v15 + v64
        v66 = v65 + v20
        v67 = v12 * v0
        v68 = tl.full((64,), v67, tl.int32)
        v69 = v66 + v68
        v70 = arg0 + v69
        v71 = tl.load(v70, mask=v23)
        v72 = v71.to(tl.float32)
        v73 = libdevice.fast_expf(v72)
        v74 = v73.to(tl.float16)
        v75 = v74.to(tl.float32)
        v76 = v75 * v59
        v77 = tl.full((64,), v62, tl.int32)
        v78 = v77 == v29
        v79 = v60 - v76
        v80 = -v76
        v81 = tl.where(v78, v79, v80)
        v82 = v81.to(tl.float16)
        v83 = arg6 + v69
        tl.store(v83, v82, mask=v23)

def launch_hecbench_master_cross_entropy_loss_bwd_f16(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    grid = (137, 128)
    launch_hecbench_master_cross_entropy_loss_bwd_f16_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

