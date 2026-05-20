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
def launch_hecbench_master_attention_merge_bf16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = -float("inf")
    v1 = 128
    v2 = 128
    v3 = 8
    v4 = 8
    v5 = float("inf")
    v6 = 0
    v7 = tl.program_id(0)
    v8 = v7
    v9 = arg8 // v3
    v10 = arg6 * arg7
    v11 = v10 * v9
    v12 = v11
    v13 = v7 * v2
    v14 = tl.arange(0, 128)
    v15 = v14
    v16 = tl.full((128,), v13, tl.int32)
    v17 = v16 + v15
    v18 = tl.full((128,), v9, tl.int32)
    v19 = v17 % v18
    v20 = v19
    v21 = v17 // v18
    v22 = tl.full((128,), arg7, tl.int32)
    v23 = v21 % v22
    v24 = v23
    v25 = v21 // v22
    v26 = v25 * v22
    v27 = v26
    v28 = tl.full((128,), arg8, tl.int32)
    v29 = v26 * v28
    v30 = v29
    v31 = v23 * v28
    v32 = v31
    v33 = v8 * v1
    v34 = tl.full((128,), v33, tl.int32)
    v35 = v14 + v34
    v36 = tl.full((128,), v12, tl.int32)
    v37 = v35 < v36
    v38 = tl.full((128,), v6, tl.int32)
    v39 = v19 == v38
    v40 = tl.full((128,), v3, tl.int32)
    v41 = v19 * v40
    v42 = v27 + v24
    v43 = arg4 + v42
    v44 = tl.load(v43, mask=v37)
    v45 = arg5 + v42
    v46 = tl.load(v45, mask=v37)
    v47 = tl.abs(v44)
    v48 = tl.full((128,), v5, tl.float32)
    v49 = v47 == v48
    v50 = tl.full((128,), v0, tl.float32)
    v51 = tl.where(v49, v50, v44)
    v52 = tl.abs(v46)
    v53 = v52 == v48
    v54 = tl.where(v53, v50, v46)
    v55 = tl.maximum(v51, v54)
    v56 = v51 - v55
    v57 = v54 - v55
    v58 = tl.exp(v56)
    v59 = tl.exp(v57)
    v60 = v58 + v59
    v61 = libdevice.fast_dividef(v58, v60)
    v62 = libdevice.fast_dividef(v59, v60)
    v63 = v41 < v28
    v64 = v37 & v63
    v65 = tl.full((128,), v4, tl.int32)
    v66 = v20 * v65
    v67 = tl.arange(0, 8)
    v68 = tl.expand_dims(v67, 0)
    v69 = tl.broadcast_to(v68, (128, 8))
    v70 = tl.expand_dims(v66, 1)
    v71 = tl.broadcast_to(v70, (128, 8))
    v72 = v69 + v71
    v73 = tl.expand_dims(v30, 1)
    v74 = tl.broadcast_to(v73, (128, 8))
    v75 = v72 + v74
    v76 = tl.expand_dims(v32, 1)
    v77 = tl.broadcast_to(v76, (128, 8))
    v78 = v75 + v77
    v79 = arg0 + v78
    v80 = arg1 + v78
    v81 = tl.expand_dims(v64, 1)
    v82 = tl.broadcast_to(v81, (128, 8))
    v83 = tl.load(v80, mask=v82)
    v84 = v83.to(tl.float32)
    v85 = tl.expand_dims(v61, 1)
    v86 = tl.broadcast_to(v85, (128, 8))
    v87 = v84 * v86
    v88 = arg2 + v78
    v89 = tl.load(v88, mask=v82)
    v90 = v89.to(tl.float32)
    v91 = tl.expand_dims(v62, 1)
    v92 = tl.broadcast_to(v91, (128, 8))
    v93 = v90 * v92
    v94 = v87 + v93
    v95 = v94.to(tl.float32)
    tl.store(v79, v95, mask=v82)
    v96 = v37 & v39
    v97 = tl.log(v60)
    v98 = v97 + v55
    v99 = arg3 + v42
    tl.store(v99, v98, mask=v96)

def launch_hecbench_master_attention_merge_bf16(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 8
    v1 = 127
    v2 = 128
    v3 = arg8 // v0
    v4 = arg6 * arg7
    v5 = v4 * v3
    v6 = v5 + v1
    v7 = v6 // v2
    v8 = int(v7)
    grid = (v8,)
    launch_hecbench_master_attention_merge_bf16_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

