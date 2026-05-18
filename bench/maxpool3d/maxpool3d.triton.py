import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_maxpool3d_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 8
    v1 = 4
    v2 = 16
    v3 = 2
    v4 = 0.0
    v5 = -1
    v6 = 4
    v7 = 8
    v8 = 2
    v9 = tl.program_id(0)
    v10 = v9
    v11 = tl.program_id(1)
    v12 = v11
    v13 = tl.program_id(2)
    v14 = v13
    v15 = arg3
    v16 = arg2 // v8
    v17 = v16
    v18 = arg3 // v8
    v19 = v18
    v20 = arg2
    v21 = v11 * v7
    v22 = v13 * v6
    v23 = tl.arange(0, 8)
    v24 = tl.expand_dims(v23, 1)
    v25 = tl.expand_dims(v24, 2)
    v26 = tl.broadcast_to(v25, (8, 8, 4))
    v27 = tl.expand_dims(v23, 0)
    v28 = tl.expand_dims(v27, 2)
    v29 = tl.broadcast_to(v28, (8, 8, 4))
    v30 = tl.arange(0, 4)
    v31 = tl.expand_dims(v30, 0)
    v32 = tl.expand_dims(v31, 1)
    v33 = tl.broadcast_to(v32, (8, 8, 4))
    v34 = v29
    v35 = tl.full((8, 8, 4), v21, tl.int32)
    v36 = v35 + v34
    v37 = v33
    v38 = tl.full((8, 8, 4), v22, tl.int32)
    v39 = v38 + v37
    v40 = tl.full((8, 8, 4), v17, tl.int32)
    v41 = tl.full((8, 8, 4), v10, tl.int32)
    mask0 = v26 + v41 * 8 - v40 >= 0
    v42 = tl.full((8, 8, 4), v18, tl.int32)
    v43 = v36 >= v42
    v44 = tl.full((8, 8, 4), v5, tl.int1)
    v45 = tl.where(mask0, v44, v43)
    v46 = tl.full((8, 8, 4), arg4, tl.int32)
    v47 = v39 >= v46
    v48 = tl.where(v45, v44, v47)
    v49 = v48 ^ v44
    v50 = tl.full((8, 8, 4), v4, tl.float32)
    v52 = v50
    for v51 in range(0, 2):
        v54 = v52
        for v53 in range(0, 2):
            v55 = tl.full((8, 8, 4), v3, tl.int32)
            v56 = v26 * v55
            v57 = tl.full((8, 8, 4), v53, tl.int32)
            v58 = v57 + v56
            v59 = v10 * v2
            v60 = tl.full((8, 8, 4), v59, tl.int32)
            v61 = v58 + v60
            v62 = v29 * v55
            v63 = tl.full((8, 8, 4), v51, tl.int32)
            v64 = v63 + v62
            v65 = v12 * v2
            v66 = tl.full((8, 8, 4), v65, tl.int32)
            v67 = v64 + v66
            v68 = v14 * v1
            v69 = tl.full((8, 8, 4), v68, tl.int32)
            v70 = v33 + v69
            v71 = tl.full((8, 8, 4), v15, tl.int32)
            v72 = v70 * v71
            v73 = v67 + v72
            v74 = tl.full((8, 8, 4), v20, tl.int32)
            v75 = v73 * v74
            v76 = v61 + v75
            v77 = arg0 + v76
            v78 = tl.load(v77, mask=v49)
            v79 = tl.maximum(v54, v78)
            v54 = v79
        v52 = v54
    v80 = v10 * v0
    v81 = tl.full((8, 8, 4), v80, tl.int32)
    v82 = v26 + v81
    v83 = v12 * v0
    v84 = tl.full((8, 8, 4), v83, tl.int32)
    v85 = v29 + v84
    v86 = v14 * v1
    v87 = tl.full((8, 8, 4), v86, tl.int32)
    v88 = v33 + v87
    v89 = tl.full((8, 8, 4), v19, tl.int32)
    v90 = v88 * v89
    v91 = v85 + v90
    v92 = v91 * v40
    v93 = v82 + v92
    v94 = arg1 + v93
    tl.store(v94, v52, mask=v49)

def launch_hecbench_maxpool3d(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 2
    v1 = 8
    v2 = 4
    v3 = 7
    v4 = 3
    v5 = arg2 // v0
    v6 = arg3 // v0
    v7 = v5 + v3
    v8 = v7 // v1
    v9 = v6 + v3
    v10 = v9 // v1
    v11 = arg4 + v4
    v12 = v11 // v2
    v13 = int(v8)
    v14 = int(v10)
    v15 = int(v12)
    grid = (v13, v14, v15)
    launch_hecbench_maxpool3d_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

