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
    v1 = 0
    v2 = -8
    v3 = -1
    v4 = 256
    v5 = 32
    v6 = 32
    v7 = 32
    v8 = -32
    v9 = tl.program_id(0)
    v10 = v9
    v11 = arg3
    v12 = arg8
    v13 = v9 * v4
    v14 = tl.arange(0, 256)
    v15 = v14
    v16 = tl.full((256,), v13, tl.int32)
    v17 = v16 + v15
    v18 = v17
    v19 = tl.full((256,), v7, tl.int32)
    v20 = v18 // v19
    v21 = tl.full((256,), v6, tl.int32)
    v22 = v17 // v21
    v23 = v22.to(tl.int64)
    v24 = tl.full((256,), arg7, tl.int64)
    v25 = v23 * v24
    v26 = v25
    v27 = v17 % v21
    v28 = v14 // v19
    v29 = tl.full((256,), v3, tl.int32)
    v30 = v28 * v29
    v31 = v10 * v2
    v32 = v31 + v11
    v33 = tl.full((256,), v32, tl.int32)
    v34 = v30 + v33
    v35 = v34 + v29
    v36 = tl.full((256,), v1, tl.int32)
    v37 = v35 >= v36
    v38 = v10 * v0
    v39 = tl.full((256,), v38, tl.int32)
    v40 = v28 + v39
    v41 = arg2 + v40
    v42 = tl.load(v41, mask=v37)
    v43 = v42.to(tl.int64)
    v44 = tl.full((256,), arg6, tl.int64)
    v45 = v43 * v44
    v46 = v45
    v47 = v27.to(tl.int64)
    v48 = tl.full((256,), v8, tl.int32)
    v49 = v20 * v48
    for v50 in range(0, v12):
        v51 = v50
        v52 = v51 * v5
        v53 = tl.full((256,), v52, tl.int64)
        v54 = v47 + v53
        v55 = v54
        v56 = v50 * v7
        v57 = tl.full((256,), v56, tl.int32)
        v58 = v57 + v18
        v59 = v58 + v26
        v60 = v59 + v49
        v61 = arg4 + v60
        v62 = tl.load(v61, mask=v37)
        v63 = v55 + v46
        v64 = arg0 + v63
        tl.store(v64, v62, mask=v37)
        v65 = arg5 + v60
        v66 = tl.load(v65, mask=v37)
        v67 = arg1 + v63
        tl.store(v67, v66, mask=v37)

def launch_hecbench_master_store_kv_cache_256x1_u64_i32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 8
    v1 = 7
    v2 = arg3 + v1
    v3 = v2 // v0
    v4 = int(v3)
    v5 = int(v4)
    grid = (v5,)
    launch_hecbench_master_store_kv_cache_256x1_u64_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128)

