import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_store_kv_cache_128x2_u64_i32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = -1
    v1 = 32
    v2 = 16
    v3 = 256
    v4 = 16
    v5 = tl.program_id(0)
    v6 = arg3
    v7 = arg8
    v8 = v5 * v3
    v9 = tl.arange(0, 256)
    v10 = v9
    v11 = tl.full((256,), v8, tl.int32)
    v12 = v11 + v10
    v13 = tl.full((256,), v1, tl.int32)
    v14 = v12 // v13
    v15 = v14
    v16 = tl.full((256,), v6, tl.int32)
    v17 = v15 < v16
    v18 = v12 % v13
    v19 = tl.full((256,), v2, tl.int32)
    v20 = v18 < v19
    v21 = v18 % v19
    v22 = v14.to(tl.int64)
    v23 = tl.full((256,), arg7, tl.int64)
    v24 = v22 * v23
    v25 = v24
    v26 = v21.to(tl.int64)
    v27 = arg2 + v15
    v28 = tl.load(v27, mask=v17)
    v29 = v28.to(tl.int64)
    v30 = tl.full((256,), arg6, tl.int64)
    v31 = v29 * v30
    v32 = v31
    for v33 in range(0, v7):
        v34 = v33
        v35 = v34 * v4
        v36 = tl.full((256,), v35, tl.int64)
        v37 = v26 + v36
        v38 = v37
        v39 = v25 + v38
        v40 = v32 + v38
        v41 = v17 & v20
        v42 = arg4 + v39
        v43 = tl.load(v42, mask=v41)
        v44 = arg0 + v40
        tl.store(v44, v43, mask=v41)
        v45 = tl.full((256,), v0, tl.int1)
        v46 = v20 ^ v45
        v47 = v17 & v46
        v48 = arg5 + v39
        v49 = tl.load(v48, mask=v47)
        v50 = arg1 + v40
        tl.store(v50, v49, mask=v47)

def launch_hecbench_master_store_kv_cache_128x2_u64_i32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 7
    v1 = 8
    v2 = arg3 + v0
    v3 = v2 // v1
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_store_kv_cache_128x2_u64_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128, num_warps=8, num_stages=3)

