import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_cross_entropy_loss_bwd_f16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK: tl.constexpr):
    v0 = 707292
    v1 = -1
    v2 = 64
    v3 = 8732
    v4 = 707292
    v5 = 0
    v6 = 8732
    v7 = 64
    v8 = tl.program_id(0)
    v9 = v8
    v10 = tl.program_id(1)
    v11 = v10
    v12 = v8 * v7
    v13 = v10 * v4
    v14 = tl.arange(0, 64)
    v15 = v14
    v16 = tl.full((64,), v12, tl.int32)
    v17 = v16 + v15
    v18 = tl.full((64,), v9, tl.int32)
    mask0 = -v14 - v18 * 64 + 8731 >= 0
    v19 = v11 * v3
    v20 = tl.full((64,), v19, tl.int32)
    v21 = v14 + v20
    v22 = v9 * v2
    v23 = tl.full((64,), v22, tl.int32)
    v24 = v21 + v23
    v25 = arg3 + v24
    v26 = tl.load(v25, mask=mask0)
    v27 = v26.to(tl.int32)
    v28 = tl.full((64,), v6, tl.int32)
    v29 = v27 * v28
    v30 = tl.full((64,), v13, tl.int32)
    v31 = v30 + v29
    v32 = v31 + v17
    v33 = arg5 + v24
    v34 = tl.load(v33, mask=mask0)
    v35 = tl.full((64,), v5, tl.int64)
    v36 = v34 != v35
    v37 = mask0 & v36
    v38 = arg1 + v24
    v39 = tl.load(v38, mask=v37)
    v40 = arg2 + v24
    v41 = tl.load(v40, mask=v37)
    v42 = v39 + v41
    v43 = -v42
    v44 = tl.full((64,), v1, tl.int1)
    v45 = v36 ^ v44
    v46 = mask0 & v45
    v47 = tl.load(v38, mask=v46)
    v48 = -v47
    v49 = tl.where(v36, v43, v48)
    v50 = arg4 + v24
    v51 = tl.load(v50, mask=mask0)
    v52 = v49 * v51
    v53 = v32
    v54 = arg0 + v53
    v55 = tl.load(v54, mask=mask0)
    v56 = v52 * v55
    v57 = v56.to(tl.float32)
    v58 = v52.to(tl.float32)
    for v59 in range(0, 81):
        v60 = v59
        v61 = v59 * v3
        v62 = tl.full((64,), v61, tl.int32)
        v63 = v14 + v62
        v64 = v11 * v0
        v65 = tl.full((64,), v64, tl.int32)
        v66 = v63 + v65
        v67 = v66 + v23
        v68 = arg0 + v67
        v69 = tl.load(v68, mask=mask0)
        v70 = v69.to(tl.float32)
        v71 = libdevice.fast_expf(v70)
        v72 = v71.to(tl.float16)
        v73 = v72.to(tl.float32)
        v74 = v73 * v57
        v75 = tl.full((64,), v60, tl.int32)
        v76 = v75 == v27
        v77 = v58 - v74
        v78 = -v74
        v79 = tl.where(v76, v77, v78)
        v80 = v79.to(tl.float16)
        v81 = arg6 + v67
        tl.store(v81, v80, mask=mask0)

def launch_hecbench_master_cross_entropy_loss_bwd_f16(arg0, arg1, arg2, arg3, arg4, arg5, arg6):
    grid = (137, 128)
    launch_hecbench_master_cross_entropy_loss_bwd_f16_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, BLOCK=128)

