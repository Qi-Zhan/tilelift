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
def launch_hecbench_master_geglu_scalar_repaired_kernel(arg0, arg1, arg2, BLOCK: tl.constexpr):
    v0 = 1280
    v1 = 256
    v2 = 1.0
    v3 = 0.5
    v4 = 0.707106769
    v5 = tl.program_id(0)
    v6 = v5
    v7 = arg2
    v8 = tl.arange(0, 256)
    v9 = v6 * v1
    v10 = tl.full((256,), v9, tl.int32)
    v11 = v8 + v10
    v12 = v7 * v0
    v13 = tl.full((256,), v12, tl.int32)
    v14 = v11 < v13
    v15 = tl.full((256,), v0, tl.int32)
    v16 = v11 // v15
    v17 = v16 * v15
    v18 = v11 + v17
    v19 = arg1 + v18
    v20 = tl.load(v19, mask=v14)
    v21 = v18 + v15
    v22 = arg1 + v21
    v23 = tl.load(v22, mask=v14)
    v24 = tl.full((256,), v3, tl.float32)
    v25 = v23 * v24
    v26 = tl.full((256,), v4, tl.float32)
    v27 = v23 * v26
    v28 = libdevice.erf(v27)
    v29 = tl.full((256,), v2, tl.float32)
    v30 = v28 + v29
    v31 = v25 * v30
    v32 = v20 * v31
    v33 = arg0 + v11
    tl.store(v33, v32, mask=v14)

def launch_hecbench_master_geglu_scalar_repaired(arg0, arg1, arg2):
    v0 = 1280
    v1 = 256
    v2 = 255
    v3 = arg2 * v0
    v4 = v3 + v2
    v5 = v4 // v1
    v6 = int(v5)
    v7 = int(v6)
    grid = (v7,)
    launch_hecbench_master_geglu_scalar_repaired_kernel[grid](arg0, arg1, arg2, BLOCK=128)

