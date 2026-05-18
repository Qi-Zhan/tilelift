import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_upsample_backward1_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 0
    v2 = 2
    v3 = 2
    v4 = 0.0
    v5 = tl.program_id(0)
    v6 = v5
    v7 = arg2.to(tl.int64)
    v8 = arg3.to(tl.int64)
    v9 = v7 * v8
    v10 = arg4.to(tl.int64)
    v11 = arg5.to(tl.int64)
    v12 = arg5
    v13 = v10 * v3
    v14 = v11 * v3
    v15 = v13 * v14
    v16 = v10 * v11
    v17 = v8 * v16
    v18 = v9 * v16
    v19 = v18
    v20 = v12 * v2
    v21 = v5.to(tl.int64)
    v22 = v21 * v0
    v23 = tl.arange(0, 256)
    v24 = v23
    v25 = v24.to(tl.int64)
    v26 = tl.full((256,), v22, tl.int64)
    v27 = v26 + v25
    v28 = tl.full((256,), v11, tl.int64)
    v29 = v27 % v28
    v30 = v29
    v31 = v27
    v32 = tl.full((256,), v12, tl.int32)
    v33 = v31 % v32
    v34 = v33 + v32
    v35 = tl.full((256,), v1, tl.int32)
    v36 = v33 < v35
    v37 = tl.where(v36, v34, v33)
    v38 = v27 // v28
    v39 = tl.full((256,), v10, tl.int64)
    v40 = v38 % v39
    v41 = tl.full((256,), v3, tl.int64)
    v42 = v40 * v41
    v43 = tl.full((256,), v14, tl.int64)
    v44 = v42 * v43
    v45 = v44
    v46 = v40 * v28
    v47 = v46
    v48 = tl.full((256,), v16, tl.int64)
    v49 = v27 // v48
    v50 = tl.full((256,), v8, tl.int64)
    v51 = v49 % v50
    v52 = tl.full((256,), v15, tl.int64)
    v53 = v51 * v52
    v54 = v53
    v55 = v51 * v48
    v56 = v55
    v57 = tl.full((256,), v17, tl.int64)
    v58 = v27 // v57
    v59 = v58 * v50
    v60 = v59 * v52
    v61 = v60
    v62 = v59 * v48
    v63 = v62
    v64 = tl.full((256,), v19, tl.int32)
    v65 = tl.full((256,), v6, tl.int32)
    mask0 = -v23 - v65 * 256 + v64 - 1 >= 0
    v66 = tl.full((256,), v2, tl.int32)
    v67 = v30 * v66
    v68 = tl.full((256,), v4, tl.float32)
    v70 = v68
    for v69 in range(0, 2):
        v71 = v69 * v20
        v73 = v70
        for v72 in range(0, 2):
            v74 = tl.full((256,), v72, tl.int32)
            v75 = v74 + v61
            v76 = v75 + v54
            v77 = v76 + v45
            v78 = v77 + v67
            v79 = tl.full((256,), v71, tl.int32)
            v80 = v78 + v79
            v81 = arg1 + v80
            v82 = tl.load(v81, mask=mask0)
            v83 = v73 + v82
            v73 = v83
        v70 = v73
    v84 = v63 + v56
    v85 = v84 + v47
    v86 = v85 + v37
    v87 = arg0 + v86
    tl.store(v87, v70, mask=mask0)

def launch_hecbench_master_upsample_backward1(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 255
    v1 = 256
    v2 = int(arg2)
    v3 = int(arg3)
    v4 = v2 * v3
    v5 = int(arg4)
    v6 = v4 * v5
    v7 = int(arg5)
    v8 = v6 * v7
    v9 = v8 + v0
    v10 = v9 // v1
    v11 = int(v10)
    v12 = int(v11)
    grid = (v12,)
    launch_hecbench_master_upsample_backward1_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

# unsupported host function: _Z8ceil_divImiET_S0_T0_

