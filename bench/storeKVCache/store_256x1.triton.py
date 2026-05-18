import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_store_kv_cache_256x1_u64_i32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = 8
    v1 = 256
    v2 = 32
    v3 = 32
    v4 = 32
    v5 = -1
    v6 = -32
    v7 = 0
    v8 = tl.program_id(0)
    v9 = v8
    v10 = arg3
    v11 = arg8
    v12 = v8 * v1
    v13 = tl.arange(0, 256)
    v14 = v13
    v15 = tl.full((256,), v12, tl.int32)
    v16 = v15 + v14
    v17 = v16
    v18 = tl.full((256,), v5, tl.int32)
    v19 = v18 - v17
    v20 = tl.full((256,), v7, tl.int32)
    v21 = v17 < v20
    v22 = tl.where(v21, v19, v17)
    v23 = tl.full((256,), v4, tl.int32)
    v24 = v22 // v23
    v25 = v18 - v24
    v26 = tl.where(v21, v25, v24)
    v27 = tl.full((256,), v3, tl.int32)
    v28 = v16 // v27
    v29 = v28.to(tl.int64)
    v30 = tl.full((256,), arg7, tl.int64)
    v31 = v29 * v30
    v32 = v31
    v33 = v16 % v27
    v34 = tl.full((256,), v10, tl.int32)
    v35 = tl.full((256,), v9, tl.int32)
    mask0 = -(v13 // 32) + v35 * -8 + v34 - 1 >= 0
    v36 = v13 // v23
    v37 = v9 * v0
    v38 = tl.full((256,), v37, tl.int32)
    v39 = v36 + v38
    v40 = arg2 + v39
    v41 = tl.load(v40, mask=mask0)
    v42 = v41.to(tl.int64)
    v43 = tl.full((256,), arg6, tl.int64)
    v44 = v42 * v43
    v45 = v44
    v46 = v33.to(tl.int64)
    v47 = tl.full((256,), v6, tl.int32)
    v48 = v26 * v47
    for v49 in range(0, v11):
        v50 = v49
        v51 = v50 * v2
        v52 = tl.full((256,), v51, tl.int64)
        v53 = v46 + v52
        v54 = v53
        v55 = v49 * v4
        v56 = tl.full((256,), v55, tl.int32)
        v57 = v56 + v17
        v58 = v57 + v32
        v59 = v58 + v48
        v60 = arg4 + v59
        v61 = tl.load(v60, mask=mask0)
        v62 = v54 + v45
        v63 = arg0 + v62
        tl.store(v63, v61, mask=mask0)
        v64 = arg5 + v59
        v65 = tl.load(v64, mask=mask0)
        v66 = arg1 + v62
        tl.store(v66, v65, mask=mask0)

def launch_hecbench_master_store_kv_cache_256x1_u64_i32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 8
    v1 = 7
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_store_kv_cache_256x1_u64_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

