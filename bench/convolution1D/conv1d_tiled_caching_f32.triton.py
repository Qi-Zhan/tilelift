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
        v29 = v9 * v2
        v30 = tl.full((1024,), v29, tl.int32)
        v31 = v17 + v30
        v32 = tl.full((1024,), v24, tl.int32)
        v33 = v31 + v32
        v34 = tl.full((1024,), v12, tl.int32)
        v35 = v34 <= v33
        v36 = v10 + v12
        v37 = tl.full((1024,), v36, tl.int32)
        v38 = v33 < v37
        v39 = v35 & v38
        v40 = v17 + v32
        v41 = v34 <= v40
        v42 = tl.full((1024,), v16, tl.int32)
        v43 = v28 < v42
        v44 = tl.full((1024,), v7, tl.int1)
        v45 = tl.where(v41, v43, v44)
        v46 = v39 & v45
        v47 = v12 * v1
        v48 = tl.full((1024,), v47, tl.int32)
        v49 = v33 + v48
        v50 = arg0 + v49
        v51 = tl.load(v50, mask=v46)
        v52 = arg2 + v24
        v53 = v52 + tl.full((1024,), 0, tl.int32)
        v56 = tl.max(v46.to(tl.int32), axis=0)
        v57 = v56 != 0
        v55 = tl.load(v52, mask=v57, other=0)
        v58 = tl.full((1024,), v55, tl.float32)
        v54 = tl.where(v46, v58, tl.full((1024,), 0, tl.float32))
        v59 = v51 * v54
        v60 = v25 + v59
        v61 = tl.full((1024,), v0, tl.int1)
        v62 = v45 ^ v61
        v63 = v39 & v62
        v64 = tl.load(v50, mask=v63)
        v67 = tl.max(v63.to(tl.int32), axis=0)
        v68 = v67 != 0
        v66 = tl.load(v52, mask=v68, other=0)
        v69 = tl.full((1024,), v66, tl.float32)
        v65 = tl.where(v63, v69, tl.full((1024,), 0, tl.float32))
        v70 = v64 * v65
        v71 = v25 + v70
        v72 = tl.where(v45, v60, v71)
        v73 = tl.where(v39, v72, v25)
        v25 = v73
    v74 = v9 * v2
    v75 = tl.full((1024,), v74, tl.int32)
    v76 = v17 + v75
    v77 = arg1 + v76
    tl.store(v77, v25)

def launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 1024
    v1 = arg3 // v0
    v2 = int(v1)
    grid = (v2,)
    launch_hecbench_master_convolution1d_conv1d_tiled_caching_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)
