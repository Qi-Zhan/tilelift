import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_permute_qkv_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 256
    v2 = 2
    v3 = 0
    v4 = 2
    v5 = 3
    v6 = tl.program_id(0)
    v7 = v6
    v8 = arg4 // arg5
    v9 = arg2 * arg3
    v10 = v9 * arg4
    v11 = v10
    v12 = arg2 * v2
    v13 = v12 * arg3
    v14 = v13 * arg4
    v15 = v14
    v16 = v8
    v17 = arg3 * v8
    v18 = v17
    v19 = arg5 * v8
    v20 = v19
    v21 = v19 * arg3
    v22 = arg2 * v19
    v23 = v22 * arg3
    v24 = v23
    v25 = v20 * v4
    v26 = v6 * v1
    v27 = tl.arange(0, 256)
    v28 = v27
    v29 = tl.full((256,), v26, tl.int32)
    v30 = v29 + v28
    v31 = tl.full((256,), v21, tl.int32)
    v32 = v30 // v31
    v33 = tl.full((256,), arg3, tl.int32)
    v34 = v32 * v33
    v35 = tl.full((256,), v5, tl.int32)
    v36 = v34 * v35
    v37 = tl.full((256,), v19, tl.int32)
    v38 = v36 * v37
    v39 = v38
    v40 = v30 % v31
    v41 = v40
    v42 = tl.full((256,), v18, tl.int32)
    v43 = v41 % v42
    v44 = v43 + v42
    v45 = tl.full((256,), v3, tl.int32)
    v46 = v43 < v45
    v47 = tl.where(v46, v44, v43)
    v48 = tl.full((256,), v16, tl.int32)
    v49 = v47 % v48
    v50 = v49 + v48
    v51 = v49 < v45
    v52 = tl.where(v51, v50, v49)
    v53 = tl.full((256,), v17, tl.int32)
    v54 = v40 % v53
    v55 = v54
    v56 = v55 % v48
    v57 = v56 + v48
    v58 = v56 < v45
    v59 = tl.where(v58, v57, v56)
    v60 = tl.full((256,), v8, tl.int32)
    v61 = v54 // v60
    v62 = v61 * v35
    v63 = v62 * v37
    v64 = v63
    v65 = v40 // v53
    v66 = v65 * v60
    v67 = v66
    v68 = tl.full((256,), v24, tl.int32)
    v69 = tl.full((256,), v7, tl.int32)
    mask0 = -v27 - v69 * 256 + v68 - 1 >= 0
    v70 = v39 + v64
    v71 = v70 + v67
    v72 = v71 + v59
    v73 = arg1 + v72
    v74 = tl.load(v73, mask=mask0)
    v75 = v7 * v0
    v76 = tl.full((256,), v75, tl.int32)
    v77 = v27 + v76
    v78 = arg0 + v77
    tl.store(v78, v74, mask=mask0)
    v79 = tl.full((256,), v20, tl.int32)
    v80 = v72 + v79
    v81 = arg1 + v80
    v82 = tl.load(v81, mask=mask0)
    v83 = tl.full((256,), v11, tl.int32)
    v84 = v27 + v83
    v85 = v84 + v76
    v86 = arg0 + v85
    tl.store(v86, v82, mask=mask0)
    v87 = tl.full((256,), v25, tl.int32)
    v88 = v71 + v87
    v89 = v88 + v52
    v90 = arg1 + v89
    v91 = tl.load(v90, mask=mask0)
    v92 = tl.full((256,), v15, tl.int32)
    v93 = v27 + v92
    v94 = v93 + v76
    v95 = arg0 + v94
    tl.store(v95, v91, mask=mask0)

def launch_hecbench_master_permute_qkv_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 255
    v1 = 256
    v2 = arg2 * arg3
    v3 = v2 * arg4
    v4 = v3 + v0
    v5 = v4 // v1
    v6 = int(v5)
    grid = (v6,)
    launch_hecbench_master_permute_qkv_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

