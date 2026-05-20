import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32_kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK: tl.constexpr):
    v0 = 0
    v1 = -8
    v2 = 32
    v3 = -1
    v4 = 256
    v5 = 32
    v6 = 128
    v7 = 4
    v8 = tl.program_id(0)
    v9 = v8
    v10 = arg3
    v11 = arg8
    v12 = v8 * v4
    v13 = tl.arange(0, 256)
    v14 = tl.full((256,), v3, tl.int32)
    v15 = v13 * v14
    v16 = tl.full((256,), v2, tl.int32)
    v17 = v15 // v16
    v18 = v9 * v1
    v19 = tl.full((256,), v18, tl.int32)
    v20 = v17 + v19
    v21 = tl.full((256,), v10, tl.int32)
    v22 = v20 + v21
    v23 = v22 + v14
    v24 = tl.full((256,), v0, tl.int32)
    v25 = v23 >= v24
    v26 = v13
    v27 = tl.full((256,), v12, tl.int32)
    v28 = v27 + v26
    v29 = tl.full((256,), v5, tl.int32)
    v30 = v28 // v29
    v31 = v28 % v29
    v32 = v30.to(tl.int64)
    v33 = tl.full((256,), arg7, tl.int64)
    v34 = v32 * v33
    v35 = v34
    v36 = v30
    v37 = arg2 + v36
    v38 = tl.load(v37, mask=v25)
    v39 = v38.to(tl.int64)
    v40 = tl.full((256,), arg6, tl.int64)
    v41 = v39 * v40
    v42 = v41
    v43 = v31.to(tl.int64)
    v44 = tl.full((256,), v7, tl.int64)
    v45 = v43 * v44
    for v46 in range(0, v11):
        v47 = v46
        v48 = v47 * v6
        v49 = tl.full((256,), v48, tl.int64)
        v50 = v45 + v49
        v51 = v50
        v52 = v35 + v51
        v53 = v42 + v51
        v54 = tl.expand_dims(v52, 1)
        v55 = tl.broadcast_to(v54, (256, 4))
        v56 = tl.arange(0, 4)
        v57 = tl.expand_dims(v56, 0)
        v58 = tl.broadcast_to(v57, (256, 4))
        v59 = v55 + v58
        v60 = arg4 + v59
        v61 = tl.expand_dims(v25, 1)
        v62 = tl.broadcast_to(v61, (256, 4))
        v63 = tl.load(v60, mask=v62)
        v64 = tl.expand_dims(v53, 1)
        v65 = tl.broadcast_to(v64, (256, 4))
        v66 = v65 + v58
        v67 = arg0 + v66
        tl.store(v67, v63, mask=v62)
        v68 = arg5 + v59
        v69 = tl.load(v68, mask=v62)
        v70 = arg1 + v66
        tl.store(v70, v69, mask=v62)

def launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32(arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8):
    v0 = 7
    v1 = 8
    v2 = arg3 + v0
    v3 = v2 // v1
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_store_kv_cache_256x1_v4_u64_i32_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, BLOCK=128, num_warps=8, num_stages=3)

