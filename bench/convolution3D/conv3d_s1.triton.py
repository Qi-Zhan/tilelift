import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_convolution3d_s1_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = 0.0
    v1 = 16
    v2 = 1
    v3 = tl.program_id(0)
    v4 = tl.program_id(1)
    v5 = v4
    v6 = tl.program_id(2)
    v7 = arg8
    v8 = arg4
    v9 = arg7 - arg8
    v10 = v9 + v2
    v11 = arg6 - arg8
    v12 = v11 + v2
    v13 = v11 + v1
    v14 = v13 // v1
    v15 = arg6
    v16 = arg7
    v17 = v3 * arg4
    v18 = v17 * arg7
    v19 = v18 * arg6
    v20 = v19
    v21 = v3 * arg5
    v22 = v21 * v10
    v23 = v22 * v12
    v24 = v23
    v25 = v4 * v10
    v26 = v25 * v12
    v27 = v26
    v28 = v6 % v14
    v29 = v28 * v1
    v30 = v6 // v14
    v31 = v30 * v1
    v32 = v24 + v27
    v33 = tl.arange(0, 16)
    v34 = tl.expand_dims(v33, 1)
    v35 = tl.broadcast_to(v34, (16, 16))
    v36 = tl.expand_dims(v33, 0)
    v37 = tl.broadcast_to(v36, (16, 16))
    v38 = v37
    v39 = tl.full((16, 16), v31, tl.int32)
    v40 = v39 + v38
    v41 = v40
    v42 = tl.full((16, 16), v12, tl.int32)
    v43 = v40 * v42
    v44 = v43
    v45 = v35
    v46 = tl.full((16, 16), v29, tl.int32)
    v47 = v46 + v45
    v48 = v47
    v49 = tl.full((16, 16), v10, tl.int32)
    v50 = v40 < v49
    v51 = v47 < v42
    v52 = v50 & v51
    v53 = tl.full((16, 16), v0, tl.float32)
    v55 = v53
    for v54 in range(0, v8):
        v56 = v54 * v16
        v57 = v56 * v15
        v59 = v55
        for v58 in range(0, v7):
            v60 = tl.full((16, 16), v58, tl.int32)
            v61 = v60 + v41
            v62 = tl.full((16, 16), v15, tl.int32)
            v63 = v61 * v62
            v65 = v59
            for v64 in range(0, v7):
                v66 = v64 + v20
                v67 = tl.full((16, 16), v66, tl.int32)
                v68 = v67 + v48
                v69 = tl.full((16, 16), v57, tl.int32)
                v70 = v68 + v69
                v71 = v70 + v63
                v72 = arg0 + v71
                v73 = tl.load(v72, mask=v52)
                v74 = v5 * v8
                v75 = v74 * v7
                v76 = v75 * v7
                v77 = v64 + v76
                v78 = v58 * v7
                v79 = v77 + v78
                v80 = v54 * v7
                v81 = v80 * v7
                v82 = v79 + v81
                v83 = arg1 + v82
                v84 = v83 + tl.full((16, 16), 0, tl.int32)
                v87 = tl.max(v52.to(tl.int32), axis=0)
                v88 = tl.max(v87.to(tl.int32), axis=0)
                v89 = v88 != 0
                v86 = tl.load(v83, mask=v89, other=0)
                v90 = tl.full((16, 16), v86, tl.float32)
                v85 = tl.where(v52, v90, tl.full((16, 16), 0, tl.float32))
                v91 = v73 * v85
                v92 = v65 + v91
                v65 = v92
            v59 = v65
        v55 = v59
    v93 = tl.full((16, 16), v32, tl.int32)
    v94 = v93 + v44
    v95 = v94 + v48
    v96 = arg2 + v95
    tl.store(v96, v55, mask=v52)

def launch_hecbench_master_convolution3d_s1_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 16
    v1 = arg7 - arg8
    v2 = arg6 - arg8
    v3 = v2 + v0
    v4 = v3 // v0
    v5 = v1 + v0
    v6 = v5 // v0
    v7 = v6 * v4
    v8 = int(arg3)
    v9 = int(arg5)
    v10 = int(v7)
    grid = (v8, v9, v10)
    launch_hecbench_master_convolution3d_s1_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

