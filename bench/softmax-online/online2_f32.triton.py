import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def _tilelift_reduce_0(lhs0, lhs1, rhs0, rhs1):
    v0 = rhs1 > lhs1
    v1 = tl.where(v0, rhs1, lhs1)
    v2 = lhs1 - rhs1
    v3 = tl.exp(v2)
    v4 = lhs0 * v3
    v5 = rhs1 - lhs1
    v6 = tl.exp(v5)
    v7 = rhs0 * v6
    v8 = tl.where(v0, rhs0, v7)
    v9 = tl.where(v0, v4, lhs0)
    v10 = v9 + v8
    return v10, v1

@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=3),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=[],
    restore_value=["arg0"],
)
@triton.jit
def launch_hecbench_master_softmax_online2_f32_kernel(arg0, arg1, arg2, arg3, BLOCK: tl.constexpr):
    v0 = -float("inf")
    v1 = 1
    v2 = 31
    v3 = 0
    v4 = -8
    v5 = -1
    v6 = 8
    v7 = 0.0
    v8 = 32
    v9 = 32
    v10 = tl.program_id(0)
    v11 = v10
    v12 = arg2
    v13 = arg3
    v14 = v10 * v6
    v15 = tl.arange(0, 256)
    v16 = tl.full((256,), v8, tl.int32)
    v17 = v15 % v16
    v18 = v15
    v19 = tl.full((256,), v9, tl.int32)
    v20 = v18 // v19
    v21 = tl.full((256,), v14, tl.int32)
    v22 = v21 + v20
    v23 = tl.full((256,), arg3, tl.int32)
    v24 = v22 * v23
    v25 = v24
    v26 = tl.full((256,), v13, tl.int32)
    v27 = v15 < v26
    v28 = v15 // v16
    v29 = tl.full((256,), v5, tl.int32)
    v30 = v28 * v29
    v31 = v11 * v4
    v32 = v31 + v12
    v33 = tl.full((256,), v32, tl.int32)
    v34 = v30 + v33
    v35 = v34 + v29
    v36 = tl.full((256,), v3, tl.int32)
    v37 = v35 >= v36
    v38 = v27 & v37
    v39 = tl.full((256,), v7, tl.float32)
    v40 = tl.full((256,), v0, tl.float32)
    v41 = v13 < v3
    v42 = tl.where(v41, v3, v13)
    v43 = v42 + v2
    v44 = v43 // v8
    v46 = v39
    v47 = v40
    for v45 in range(v3, v44, v1):
        v48 = v45 * v8
        v49 = tl.full((256,), v48, tl.int32)
        v50 = v17 + v49
        v51 = v50 < v26
        v52 = v38 & v51
        v53 = v50 + v25
        v54 = arg1 + v53
        v55 = tl.load(v54, mask=v52)
        v56 = tl.maximum(v47, v55)
        v57 = v47 - v56
        v58 = tl.exp(v57)
        v59 = v46 * v58
        v60 = v55 - v56
        v61 = tl.exp(v60)
        v62 = v59 + v61
        v63 = tl.where(v52, v62, v46)
        v64 = tl.where(v52, v56, v47)
        v46, v47 = v63, v64
    v65 = tl.reshape(v46, (8, 32))
    v66 = tl.reshape(v47, (8, 32))
    v67, v68 = tl.reduce((v65, v66), axis=1, combine_fn=_tilelift_reduce_0)
    v70 = tl.expand_dims(v67, 1)
    v71 = tl.broadcast_to(v70, (8, 32))
    v69 = tl.reshape(v71, (256,))
    v73 = tl.expand_dims(v68, 1)
    v74 = tl.broadcast_to(v73, (8, 32))
    v72 = tl.reshape(v74, (256,))
    for v75 in range(v3, v44, v1):
        v76 = v75 * v8
        v77 = tl.full((256,), v76, tl.int32)
        v78 = v17 + v77
        v79 = v78 < v26
        v80 = v38 & v79
        v81 = v78 + v25
        v82 = arg1 + v81
        v83 = tl.load(v82, mask=v80)
        v84 = v83 - v72
        v85 = tl.exp(v84)
        v86 = libdevice.fast_dividef(v85, v69)
        v87 = arg0 + v81
        tl.store(v87, v86, mask=v80)

def launch_hecbench_master_softmax_online2_f32(arg0, arg1, arg2, arg3):
    v0 = 256
    v1 = 32
    v2 = 255
    v3 = arg2 * v1
    v4 = v3 + v2
    v5 = v4 // v0
    v6 = int(v5)
    grid = (v6,)
    launch_hecbench_master_softmax_online2_f32_kernel[grid](arg0, arg1, arg2, arg3, BLOCK=128)

