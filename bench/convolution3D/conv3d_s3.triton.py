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
def launch_hecbench_master_convolution3d_s3_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = 15
    v1 = 4
    v2 = 0.0
    v3 = 16
    v4 = 1
    v5 = tl.program_id(0)
    v6 = tl.program_id(1)
    v7 = tl.program_id(2)
    v8 = arg8
    v9 = arg4
    v10 = v6 * arg5
    v11 = arg7 - arg8
    v12 = v11 + v4
    v13 = v10 * v12
    v14 = arg6 - arg8
    v15 = v14 + v4
    v16 = v13 * v15
    v17 = v16
    v18 = v7 * v12
    v19 = v18 * v15
    v20 = v19
    v21 = v17 + v20
    v22 = tl.full((256,), v21, tl.int32)
    v23 = v14 + v3
    v24 = v23 // v3
    v25 = v5 // v24
    v26 = v25 * v3
    v27 = tl.full((256,), v26, tl.int32)
    v28 = tl.arange(0, 256)
    v29 = tl.full((256,), v1, tl.int32)
    v30 = v28 >> v29
    v31 = v30
    v32 = v27 + v31
    v33 = tl.full((256,), v15, tl.int32)
    v34 = v32 * v33
    v35 = v34
    v36 = v22 + v35
    v37 = v5 % v24
    v38 = v37 * v3
    v39 = tl.full((256,), v38, tl.int32)
    v40 = tl.full((256,), v0, tl.int32)
    v41 = v28 & v40
    v42 = v41
    v43 = v39 + v42
    v44 = v43
    v45 = v36 + v44
    v46 = arg2 + v45
    v47 = tl.full((256,), v2, tl.float32)
    v49 = v47
    for v48 in range(0, v9):
        v50 = tl.full((256,), v12, tl.int32)
        v51 = v32 < v50
        v52 = v43 < v33
        v53 = v51 & v52
        v55 = v49
        for v54 in range(0, v8):
            v57 = v55
            for v56 in range(0, v8):
                v58 = v6 * arg4
                v59 = v58 * arg7
                v60 = v59 * arg6
                v61 = v60
                v62 = v56 + v61
                v63 = tl.full((256,), v62, tl.int32)
                v64 = v63 + v44
                v65 = arg7
                v66 = v48 * v65
                v67 = arg6
                v68 = v66 * v67
                v69 = tl.full((256,), v68, tl.int32)
                v70 = v64 + v69
                v71 = tl.full((256,), v54, tl.int32)
                v72 = v32
                v73 = v71 + v72
                v74 = tl.full((256,), v67, tl.int32)
                v75 = v73 * v74
                v76 = v70 + v75
                v77 = arg0 + v76
                v78 = tl.load(v77, mask=v53)
                v79 = v7
                v80 = v79 * v9
                v81 = v80 * v8
                v82 = v81 * v8
                v83 = v56 + v82
                v84 = v54 * v8
                v85 = v83 + v84
                v86 = v48 * v8
                v87 = v86 * v8
                v88 = v85 + v87
                v89 = arg1 + v88
                v90 = v89 + tl.full((256,), 0, tl.int32)
                v93 = tl.max(v53.to(tl.int32), axis=0)
                v94 = v93 != 0
                v92 = tl.load(v89, mask=v94, other=0)
                v95 = tl.full((256,), v92, tl.float32)
                v91 = tl.where(v53, v95, tl.full((256,), 0, tl.float32))
                v96 = v78 * v91
                v97 = v57 + v96
                v98 = tl.where(v53, v97, v57)
                v57 = v98
            v99 = tl.where(v53, v57, v55)
            v55 = v99
        v100 = tl.where(v53, v55, v49)
        v49 = v100
    v101 = tl.full((256,), v12, tl.int32)
    v102 = v32 < v101
    v103 = v43 < v33
    v104 = v102 & v103
    tl.store(v46, v49, mask=v104)

def launch_hecbench_master_convolution3d_s3_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 16
    v1 = arg7 - arg8
    v2 = arg6 - arg8
    v3 = v2 + v0
    v4 = v3 // v0
    v5 = v1 + v0
    v6 = v5 // v0
    v7 = v6 * v4
    v8 = int(v7)
    v9 = int(arg3)
    v10 = int(arg5)
    grid = (v8, v9, v10)
    launch_hecbench_master_convolution3d_s3_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

