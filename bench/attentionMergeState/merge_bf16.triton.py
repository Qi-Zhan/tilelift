import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_attention_merge_bf16_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = -float("inf")
    v1 = 128
    v2 = 8
    v3 = 8
    v4 = float("inf")
    v5 = 0
    v6 = tl.program_id(0)
    v7 = v6
    v8 = arg8 // v2
    v9 = arg6 * arg7
    v10 = v9 * v8
    v11 = v10
    v12 = v6 * v1
    v13 = tl.arange(0, 128)
    v14 = v13
    v15 = tl.full((128,), v12, tl.int32)
    v16 = v15 + v14
    v17 = tl.full((128,), v8, tl.int32)
    v18 = v16 % v17
    v19 = v18
    v20 = v16 // v17
    v21 = tl.full((128,), arg7, tl.int32)
    v22 = v20 % v21
    v23 = v22
    v24 = v20 // v21
    v25 = v24 * v21
    v26 = v25
    v27 = tl.full((128,), arg8, tl.int32)
    v28 = v25 * v27
    v29 = v28
    v30 = v22 * v27
    v31 = v30
    v32 = tl.full((128,), v11, tl.int32)
    v33 = tl.full((128,), v7, tl.int32)
    mask0 = -v13 - v33 * 128 + v32 - 1 >= 0
    v34 = tl.full((128,), v5, tl.int32)
    v35 = v18 == v34
    v36 = tl.full((128,), v2, tl.int32)
    v37 = v18 * v36
    v38 = v26 + v23
    v39 = arg4 + v38
    v40 = tl.load(v39, mask=mask0)
    v41 = arg5 + v38
    v42 = tl.load(v41, mask=mask0)
    v43 = tl.abs(v40)
    v44 = tl.full((128,), v4, tl.float32)
    v45 = v43 == v44
    v46 = tl.full((128,), v0, tl.float32)
    v47 = tl.where(v45, v46, v40)
    v48 = tl.abs(v42)
    v49 = v48 == v44
    v50 = tl.where(v49, v46, v42)
    v51 = tl.maximum(v47, v50)
    v52 = v47 - v51
    v53 = v50 - v51
    v54 = tl.exp(v52)
    v55 = tl.exp(v53)
    v56 = v54 + v55
    v57 = libdevice.fast_dividef(v54, v56)
    v58 = libdevice.fast_dividef(v55, v56)
    v59 = v37 < v27
    v60 = mask0 & v59
    v61 = tl.full((128,), v3, tl.int32)
    v62 = v19 * v61
    v63 = tl.arange(0, 8)
    v64 = tl.expand_dims(v63, 0)
    v65 = tl.broadcast_to(v64, (128, 8))
    v66 = tl.expand_dims(v62, 1)
    v67 = tl.broadcast_to(v66, (128, 8))
    v68 = v65 + v67
    v69 = tl.expand_dims(v29, 1)
    v70 = tl.broadcast_to(v69, (128, 8))
    v71 = v68 + v70
    v72 = tl.expand_dims(v31, 1)
    v73 = tl.broadcast_to(v72, (128, 8))
    v74 = v71 + v73
    v75 = arg0 + v74
    v76 = arg1 + v74
    v77 = tl.expand_dims(v60, 1)
    v78 = tl.broadcast_to(v77, (128, 8))
    v79 = tl.load(v76, mask=v78)
    v80 = v79.to(tl.float32)
    v81 = tl.expand_dims(v57, 1)
    v82 = tl.broadcast_to(v81, (128, 8))
    v83 = v80 * v82
    v84 = arg2 + v74
    v85 = tl.load(v84, mask=v78)
    v86 = v85.to(tl.float32)
    v87 = tl.expand_dims(v58, 1)
    v88 = tl.broadcast_to(v87, (128, 8))
    v89 = v86 * v88
    v90 = v83 + v89
    v91 = v90.to(tl.float32)
    tl.store(v75, v91, mask=v78)
    v92 = mask0 & v35
    v93 = tl.log(v56)
    v94 = v93 + v51
    v95 = arg3 + v38
    tl.store(v95, v94, mask=v92)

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

