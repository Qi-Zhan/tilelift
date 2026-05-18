import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_attention_merge_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = -float("inf")
    v1 = 128
    v2 = 4
    v3 = 0
    v4 = 4
    v5 = float("inf")
    v6 = 0
    v7 = tl.program_id(0)
    v8 = v7
    v9 = arg8 // v2
    v10 = arg6 * arg7
    v11 = v10 * v9
    v12 = v11
    v13 = arg7
    v14 = v7 * v1
    v15 = tl.arange(0, 128)
    v16 = v15
    v17 = tl.full((128,), v14, tl.int32)
    v18 = v17 + v16
    v19 = tl.full((128,), v9, tl.int32)
    v20 = v18 % v19
    v21 = v20
    v22 = v18 // v19
    v23 = tl.full((128,), arg7, tl.int32)
    v24 = v22 % v23
    v25 = tl.full((128,), arg8, tl.int32)
    v26 = v24 * v25
    v27 = v26
    v28 = v22
    v29 = tl.full((128,), v13, tl.int32)
    v30 = v28 % v29
    v31 = v30 + v29
    v32 = tl.full((128,), v3, tl.int32)
    v33 = v30 < v32
    v34 = tl.where(v33, v31, v30)
    v35 = v22 // v23
    v36 = v35 * v23
    v37 = v36 * v25
    v38 = v37
    v39 = v36
    v40 = tl.full((128,), v12, tl.int32)
    v41 = tl.full((128,), v8, tl.int32)
    mask0 = -v15 - v41 * 128 + v40 - 1 >= 0
    v42 = tl.full((128,), v6, tl.int32)
    v43 = v20 == v42
    v44 = tl.full((128,), v2, tl.int32)
    v45 = v20 * v44
    v46 = v39 + v34
    v47 = arg4 + v46
    v48 = tl.load(v47, mask=mask0)
    v49 = arg5 + v46
    v50 = tl.load(v49, mask=mask0)
    v51 = tl.abs(v48)
    v52 = tl.full((128,), v5, tl.float32)
    v53 = v51 == v52
    v54 = tl.full((128,), v0, tl.float32)
    v55 = tl.where(v53, v54, v48)
    v56 = tl.abs(v50)
    v57 = v56 == v52
    v58 = tl.where(v57, v54, v50)
    v59 = tl.maximum(v55, v58)
    v60 = v55 - v59
    v61 = v58 - v59
    v62 = tl.exp(v60)
    v63 = tl.exp(v61)
    v64 = v62 + v63
    v65 = libdevice.fast_dividef(v62, v64)
    v66 = libdevice.fast_dividef(v63, v64)
    v67 = v45 < v25
    v68 = mask0 & v67
    v69 = tl.full((128,), v4, tl.int32)
    v70 = v21 * v69
    v71 = tl.arange(0, 4)
    v72 = tl.expand_dims(v71, 0)
    v73 = tl.broadcast_to(v72, (128, 4))
    v74 = tl.expand_dims(v70, 1)
    v75 = tl.broadcast_to(v74, (128, 4))
    v76 = v73 + v75
    v77 = tl.expand_dims(v38, 1)
    v78 = tl.broadcast_to(v77, (128, 4))
    v79 = v76 + v78
    v80 = tl.expand_dims(v27, 1)
    v81 = tl.broadcast_to(v80, (128, 4))
    v82 = v79 + v81
    v83 = arg0 + v82
    v84 = arg1 + v82
    v85 = tl.expand_dims(v68, 1)
    v86 = tl.broadcast_to(v85, (128, 4))
    v87 = tl.load(v84, mask=v86)
    v88 = tl.expand_dims(v65, 1)
    v89 = tl.broadcast_to(v88, (128, 4))
    v90 = v87 * v89
    v91 = arg2 + v82
    v92 = tl.load(v91, mask=v86)
    v93 = tl.expand_dims(v66, 1)
    v94 = tl.broadcast_to(v93, (128, 4))
    v95 = v92 * v94
    v96 = v90 + v95
    tl.store(v83, v96, mask=v86)
    v97 = mask0 & v43
    v98 = tl.log(v64)
    v99 = v98 + v59
    v100 = arg3 + v46
    tl.store(v100, v99, mask=v97)

def launch_hecbench_master_attention_merge_f32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 4
    v1 = 127
    v2 = 128
    v3 = arg8 // v0
    v4 = arg6 * arg7
    v5 = v4 * v3
    v6 = v5 + v1
    v7 = v6 // v2
    v8 = int(v7)
    grid = (v8,)
    launch_hecbench_master_attention_merge_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

