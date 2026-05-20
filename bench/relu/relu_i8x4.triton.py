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
    restore_value=["arg2"],
)
@triton.jit
def launch_hecbench_master_relu_i8x4_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 8
    v2 = 16
    v3 = 24
    v4 = 0
    v5 = 255
    v6 = tl.program_id(0)
    v7 = v6
    v8 = arg0
    v9 = tl.arange(0, 256)
    v10 = v7 * v0
    v11 = tl.full((256,), v10, tl.int32)
    v12 = v9 + v11
    v13 = tl.full((256,), v8, tl.int32)
    v14 = v12 < v13
    v15 = arg1 + v12
    v16 = tl.load(v15, mask=v14)
    v17 = tl.full((256,), v5, tl.int32)
    v18 = v16 & v17
    v19 = v18.to(tl.int8)
    v20 = tl.full((256,), v1, tl.int32)
    v21 = v16 >> v20
    v22 = v21 & v17
    v23 = v22.to(tl.int8)
    v24 = tl.full((256,), v2, tl.int32)
    v25 = v16 >> v24
    v26 = v25 & v17
    v27 = v26.to(tl.int8)
    v28 = tl.full((256,), v3, tl.int32)
    v29 = v16 >> v28
    v30 = v29 & v17
    v31 = v30.to(tl.int8)
    v32 = v19.to(tl.int32)
    v33 = tl.full((256,), v4, tl.int32)
    v34 = tl.maximum(v32, v33)
    v35 = v23.to(tl.int32)
    v36 = tl.maximum(v35, v33)
    v37 = v27.to(tl.int32)
    v38 = tl.maximum(v37, v33)
    v39 = v31.to(tl.int32)
    v40 = tl.maximum(v39, v33)
    v41 = v40 << v28
    v42 = v38 << v24
    v43 = v41 | v42
    v44 = v36 << v20
    v45 = v43 | v44
    v46 = v45 | v34
    v47 = arg2 + v12
    tl.store(v47, v46, mask=v14)

def launch_hecbench_master_relu_i8x4(arg0, arg1, arg2):
    v0 = 256
    v1 = 255
    v2 = arg0 + v1
    v3 = v2 // v0
    v4 = int(v3)
    grid = (v4,)
    launch_hecbench_master_relu_i8x4_kernel[grid](arg0, arg1, arg2, BLOCK=128)

