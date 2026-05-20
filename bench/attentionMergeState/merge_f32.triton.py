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
    restore_value=["arg0", "arg3"],
)
@triton.jit
def launch_hecbench_master_attention_merge_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = -float("inf")
    v1 = 128
    v2 = 128
    v3 = 4
    v4 = 0
    v5 = 4
    v6 = float("inf")
    v7 = 0
    v8 = tl.program_id(0)
    v9 = v8
    v10 = arg8 // v3
    v11 = arg6 * arg7
    v12 = v11 * v10
    v13 = v12
    v14 = arg7
    v15 = v8 * v2
    v16 = tl.arange(0, 128)
    v17 = v16
    v18 = tl.full((128,), v15, tl.int32)
    v19 = v18 + v17
    v20 = tl.full((128,), v10, tl.int32)
    v21 = v19 % v20
    v22 = v21
    v23 = v19 // v20
    v24 = tl.full((128,), arg7, tl.int32)
    v25 = v23 % v24
    v26 = tl.full((128,), arg8, tl.int32)
    v27 = v25 * v26
    v28 = v27
    v29 = v23
    v30 = tl.full((128,), v14, tl.int32)
    v31 = v29 % v30
    v32 = v31 + v30
    v33 = tl.full((128,), v4, tl.int32)
    v34 = v31 < v33
    v35 = tl.where(v34, v32, v31)
    v36 = v23 // v24
    v37 = v36 * v24
    v38 = v37 * v26
    v39 = v38
    v40 = v37
    v41 = v9 * v1
    v42 = tl.full((128,), v41, tl.int32)
    v43 = v16 + v42
    v44 = tl.full((128,), v13, tl.int32)
    v45 = v43 < v44
    v46 = tl.full((128,), v7, tl.int32)
    v47 = v21 == v46
    v48 = tl.full((128,), v3, tl.int32)
    v49 = v21 * v48
    v50 = v40 + v35
    v51 = arg4 + v50
    v52 = tl.load(v51, mask=v45)
    v53 = arg5 + v50
    v54 = tl.load(v53, mask=v45)
    v55 = tl.abs(v52)
    v56 = tl.full((128,), v6, tl.float32)
    v57 = v55 == v56
    v58 = tl.full((128,), v0, tl.float32)
    v59 = tl.where(v57, v58, v52)
    v60 = tl.abs(v54)
    v61 = v60 == v56
    v62 = tl.where(v61, v58, v54)
    v63 = tl.maximum(v59, v62)
    v64 = v59 - v63
    v65 = v62 - v63
    v66 = tl.exp(v64)
    v67 = tl.exp(v65)
    v68 = v66 + v67
    v69 = libdevice.fast_dividef(v66, v68)
    v70 = libdevice.fast_dividef(v67, v68)
    v71 = v49 < v26
    v72 = v45 & v71
    v73 = tl.full((128,), v5, tl.int32)
    v74 = v22 * v73
    v75 = tl.arange(0, 4)
    v76 = tl.expand_dims(v75, 0)
    v77 = tl.broadcast_to(v76, (128, 4))
    v78 = tl.expand_dims(v74, 1)
    v79 = tl.broadcast_to(v78, (128, 4))
    v80 = v77 + v79
    v81 = tl.expand_dims(v39, 1)
    v82 = tl.broadcast_to(v81, (128, 4))
    v83 = v80 + v82
    v84 = tl.expand_dims(v28, 1)
    v85 = tl.broadcast_to(v84, (128, 4))
    v86 = v83 + v85
    v87 = arg0 + v86
    v88 = arg1 + v86
    v89 = tl.expand_dims(v72, 1)
    v90 = tl.broadcast_to(v89, (128, 4))
    v91 = tl.load(v88, mask=v90)
    v92 = tl.expand_dims(v69, 1)
    v93 = tl.broadcast_to(v92, (128, 4))
    v94 = v91 * v93
    v95 = arg2 + v86
    v96 = tl.load(v95, mask=v90)
    v97 = tl.expand_dims(v70, 1)
    v98 = tl.broadcast_to(v97, (128, 4))
    v99 = v96 * v98
    v100 = v94 + v99
    tl.store(v87, v100, mask=v90)
    v101 = v45 & v47
    v102 = tl.log(v68)
    v103 = v102 + v63
    v104 = arg3 + v50
    tl.store(v104, v103, mask=v101)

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

