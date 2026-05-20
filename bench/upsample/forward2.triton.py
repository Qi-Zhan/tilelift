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
    restore_value=["arg0"],
)
@triton.jit
def launch_hecbench_master_upsample_forward2_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 64
    v1 = 4
    v2 = 32
    v3 = 2
    v4 = 16
    v5 = tl.program_id(0)
    v6 = v5
    v7 = tl.program_id(1)
    v8 = v7
    v9 = tl.program_id(2)
    v10 = v9
    v11 = arg4
    v12 = arg5
    v13 = tl.arange(0, 16)
    v14 = tl.expand_dims(v13, 1)
    v15 = tl.broadcast_to(v14, (16, 16))
    v16 = tl.expand_dims(v13, 0)
    v17 = tl.broadcast_to(v16, (16, 16))
    v18 = v6 * v4
    v19 = tl.full((16, 16), v18, tl.int32)
    v20 = v15 + v19
    v21 = tl.full((16, 16), v12, tl.int32)
    v22 = v20 < v21
    v23 = v8 * v4
    v24 = tl.full((16, 16), v23, tl.int32)
    v25 = v17 + v24
    v26 = tl.full((16, 16), v11, tl.int32)
    v27 = v25 < v26
    v28 = v22 & v27
    v29 = v25 * v21
    v30 = v20 + v29
    v31 = v10 * v11
    v32 = v31 * v12
    v33 = tl.full((16, 16), v32, tl.int32)
    v34 = v30 + v33
    v35 = arg1 + v34
    v36 = tl.load(v35, mask=v28)
    v37 = tl.full((16, 16), v3, tl.int32)
    v38 = v15 * v37
    v39 = v6 * v2
    v40 = tl.full((16, 16), v39, tl.int32)
    v41 = v38 + v40
    v42 = tl.full((16, 16), v1, tl.int32)
    v43 = v17 * v42
    v44 = v8 * v0
    v45 = tl.full((16, 16), v44, tl.int32)
    v46 = v43 + v45
    v47 = v46 * v21
    v48 = v41 + v47
    v49 = v32 * v1
    v50 = tl.full((16, 16), v49, tl.int32)
    v51 = v48 + v50
    v52 = tl.expand_dims(v36, 2)
    v53 = tl.broadcast_to(v52, (16, 16, 2))
    v54 = tl.expand_dims(v51, 2)
    v55 = tl.broadcast_to(v54, (16, 16, 2))
    v56 = tl.arange(0, 2)
    v57 = tl.expand_dims(v56, 0)
    v58 = tl.expand_dims(v57, 0)
    v59 = tl.broadcast_to(v58, (16, 16, 2))
    v60 = v55 + v59
    v61 = arg0 + v60
    v62 = tl.expand_dims(v28, 2)
    v63 = tl.broadcast_to(v62, (16, 16, 2))
    tl.store(v61, v53, mask=v63)
    v64 = v12 * v3
    v65 = tl.full((16, 16), v64, tl.int32)
    v66 = v38 + v65
    v67 = v66 + v40
    v68 = v67 + v47
    v69 = v68 + v50
    v70 = tl.expand_dims(v69, 2)
    v71 = tl.broadcast_to(v70, (16, 16, 2))
    v72 = v71 + v59
    v73 = arg0 + v72
    tl.store(v73, v53, mask=v63)

def launch_hecbench_master_upsample_forward2(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 15
    v1 = 16
    v2 = arg5 + v0
    v3 = v2 // v1
    v4 = arg4 + v0
    v5 = v4 // v1
    v6 = arg2 * arg3
    v7 = int(v3)
    v8 = int(v5)
    v9 = int(v6)
    grid = (v7, v8, v9)
    launch_hecbench_master_upsample_forward2_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

