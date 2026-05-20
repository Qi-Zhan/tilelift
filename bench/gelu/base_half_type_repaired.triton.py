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
def launch_hecbench_master_gelu_base_half_type_repaired_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 5184
    v1 = 512
    v2 = 5695
    v3 = -1
    v4 = 0.5
    v5 = 1.0
    v6 = 0.797884583
    v7 = 0.0447149985
    v8 = tl.program_id(0)
    v9 = v8
    v10 = tl.program_id(1)
    v11 = v10
    v12 = arg3
    v13 = tl.arange(0, 512)
    for v14 in range(0, 11):
        v15 = tl.full((512,), v3, tl.int32)
        v16 = v13 * v15
        v17 = tl.full((512,), v2, tl.int32)
        v18 = v16 + v17
        v19 = tl.full((512,), v1, tl.int32)
        v20 = v18 // v19
        v21 = tl.full((512,), v14, tl.int32)
        v22 = v21 < v20
        v23 = v14 * v1
        v24 = tl.full((512,), v23, tl.int32)
        v25 = v13 + v24
        v26 = v9 * v0
        v27 = tl.full((512,), v26, tl.int32)
        v28 = v25 + v27
        v29 = v11 * v12
        v30 = v29 * v0
        v31 = tl.full((512,), v30, tl.int32)
        v32 = v28 + v31
        v33 = arg0 + v32
        v34 = tl.load(v33, mask=v22)
        v35 = arg1 + v25
        v36 = tl.load(v35, mask=v22)
        v37 = v34 + v36
        v38 = v37.to(tl.float32)
        v39 = tl.full((512,), v4, tl.float32)
        v40 = v38 * v39
        v41 = tl.full((512,), v7, tl.float32)
        v42 = v38 * v41
        v43 = v42 * v38
        v44 = v43 * v38
        v45 = v38 + v44
        v46 = tl.full((512,), v6, tl.float32)
        v47 = v45 * v46
        v48 = libdevice.tanh(v47)
        v49 = tl.full((512,), v5, tl.float32)
        v50 = v48 + v49
        v51 = v40 * v50
        v52 = v51.to(tl.float16)
        tl.store(v33, v52, mask=v22)

def launch_hecbench_master_gelu_base_half_type_repaired(arg0, arg1, arg2, arg3, arg4):
    v0 = int(arg3)
    v1 = int(arg2)
    grid = (v0, v1)
    launch_hecbench_master_gelu_base_half_type_repaired_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

