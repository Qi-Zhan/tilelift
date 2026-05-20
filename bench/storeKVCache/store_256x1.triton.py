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
    restore_value=["arg0", "arg1"],
)
@triton.jit
def launch_hecbench_master_store_kv_cache_256x1_u64_i32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = 8
    v1 = -8
    v2 = 256
    v3 = 32
    v4 = 32
    v5 = 32
    v6 = -1
    v7 = -32
    v8 = 0
    v9 = tl.program_id(0)
    v10 = v9
    v11 = arg3
    v12 = arg8
    v13 = v9 * v2
    v14 = tl.arange(0, 256)
    v15 = v14
    v16 = tl.full((256,), v13, tl.int32)
    v17 = v16 + v15
    v18 = v17
    v19 = tl.full((256,), v6, tl.int32)
    v20 = v19 - v18
    v21 = tl.full((256,), v8, tl.int32)
    v22 = v18 < v21
    v23 = tl.where(v22, v20, v18)
    v24 = tl.full((256,), v5, tl.int32)
    v25 = v23 // v24
    v26 = v19 - v25
    v27 = tl.where(v22, v26, v25)
    v28 = tl.full((256,), v4, tl.int32)
    v29 = v17 // v28
    v30 = v29.to(tl.int64)
    v31 = tl.full((256,), arg7, tl.int64)
    v32 = v30 * v31
    v33 = v32
    v34 = v17 % v28
    v35 = v14 // v24
    v36 = v35 * v19
    v37 = v10 * v1
    v38 = v37 + v11
    v39 = tl.full((256,), v38, tl.int32)
    v40 = v36 + v39
    v41 = v40 + v19
    v42 = v41 >= v21
    v43 = v10 * v0
    v44 = tl.full((256,), v43, tl.int32)
    v45 = v35 + v44
    v46 = arg2 + v45
    v47 = tl.load(v46, mask=v42)
    v48 = v47.to(tl.int64)
    v49 = tl.full((256,), arg6, tl.int64)
    v50 = v48 * v49
    v51 = v50
    v52 = v34.to(tl.int64)
    v53 = tl.full((256,), v7, tl.int32)
    v54 = v27 * v53
    for v55 in range(0, v12):
        v56 = v55
        v57 = v56 * v3
        v58 = tl.full((256,), v57, tl.int64)
        v59 = v52 + v58
        v60 = v59
        v61 = v55 * v5
        v62 = tl.full((256,), v61, tl.int32)
        v63 = v62 + v18
        v64 = v63 + v33
        v65 = v64 + v54
        v66 = arg4 + v65
        v67 = tl.load(v66, mask=v42)
        v68 = v60 + v51
        v69 = arg0 + v68
        tl.store(v69, v67, mask=v42)
        v70 = arg5 + v65
        v71 = tl.load(v70, mask=v42)
        v72 = arg1 + v68
        tl.store(v72, v71, mask=v42)

def launch_hecbench_master_store_kv_cache_256x1_u64_i32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 8
    v1 = 7
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_store_kv_cache_256x1_u64_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

