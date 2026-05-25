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
    restore_value=["arg1"],
)
@triton.jit
def launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = -1
    v1 = -1
    v2 = 1024
    v3 = 1024
    v4 = 1
    v5 = 2
    v6 = 0.0
    v7 = 0
    v8 = tl.program_id(0)
    v9 = v8
    v10 = arg3
    v11 = arg4 // v5
    v12 = v11
    v13 = arg4
    v14 = v8 * v3
    v15 = v8 + v4
    v16 = v15 * v3
    v17 = tl.arange(0, 1024)
    v18 = v17
    v19 = tl.full((1024,), v14, tl.int32)
    v20 = v18 + v19
    v21 = tl.full((1024,), v11, tl.int32)
    v22 = v20 - v21
    v23 = tl.full((1024,), v6, tl.float32)
    v25 = v23
    for v24 in range(0, v13):
        v26 = v24
        v27 = tl.full((1024,), v26, tl.int32)
        v28 = v22 + v27
        v29 = tl.full((1024,), v24, tl.int32)
        v30 = v17 + v29
        v31 = v9 * v2
        v32 = tl.full((1024,), v31, tl.int32)
        v33 = v30 + v32
        v34 = tl.full((1024,), v12, tl.int32)
        v35 = v34 <= v33
        v36 = v10 + v12
        v37 = tl.full((1024,), v36, tl.int32)
        v38 = v33 < v37
        v39 = v35 & v38
        v40 = v34 <= v30
        v41 = tl.full((1024,), v16, tl.int32)
        v42 = v28 < v41
        v43 = tl.full((1024,), v7, tl.int1)
        v44 = tl.where(v40, v42, v43)
        v45 = v39 & v44
        v46 = v12 * v1
        v47 = tl.full((1024,), v46, tl.int32)
        v48 = v33 + v47
        v49 = arg0 + v48
        v50 = tl.load(v49, mask=v45)
        v51 = arg2 + v24
        v52 = v51 + tl.full((1024,), 0, tl.int32)
        v55 = tl.max(v45.to(tl.int32), axis=0)
        v56 = v55 != 0
        v54 = tl.load(v51, mask=v56, other=0)
        v57 = tl.full((1024,), v54, tl.float32)
        v53 = tl.where(v45, v57, tl.full((1024,), 0, tl.float32))
        v58 = v50 * v53
        v59 = v25 + v58
        v60 = tl.full((1024,), v0, tl.int1)
        v61 = v44 ^ v60
        v62 = v39 & v61
        v63 = tl.load(v49, mask=v62)
        v66 = tl.max(v62.to(tl.int32), axis=0)
        v67 = v66 != 0
        v65 = tl.load(v51, mask=v67, other=0)
        v68 = tl.full((1024,), v65, tl.float32)
        v64 = tl.where(v62, v68, tl.full((1024,), 0, tl.float32))
        v69 = v63 * v64
        v70 = v25 + v69
        v71 = tl.where(v44, v59, v70)
        v72 = tl.where(v39, v71, v25)
        v25 = v72
    v73 = v9 * v2
    v74 = tl.full((1024,), v73, tl.int32)
    v75 = v17 + v74
    v76 = arg1 + v75
    tl.store(v76, v25)

def launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 1024
    v1 = arg3 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

