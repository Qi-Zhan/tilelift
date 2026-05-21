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
def launch_hecbench_master_quant_vllm_static_scaled_f32_kernel(arg0, arg1, arg2, arg3, arg4, BLOCK: tl.constexpr):
    v0 = 5137
    v1 = 1024
    v2 = 6160
    v3 = -1
    v4 = -128.0
    v5 = 127.0
    v6 = tl.program_id(0)
    v7 = v6
    v8 = tl.arange(0, 1024)
    for v9 in range(0, 6):
        v10 = tl.full((1024,), v3, tl.int32)
        v11 = v8 * v10
        v12 = tl.full((1024,), v2, tl.int32)
        v13 = v11 + v12
        v14 = tl.full((1024,), v1, tl.int32)
        v15 = v13 // v14
        v16 = tl.full((1024,), v9, tl.int32)
        v17 = v16 < v15
        v18 = v7 * v0
        v19 = tl.full((1024,), v18, tl.int32)
        v20 = v8 + v19
        v21 = v9 * v1
        v22 = tl.full((1024,), v21, tl.int32)
        v23 = v20 + v22
        v24 = arg0 + v23
        v25 = tl.load(v24, mask=v17)
        v26 = tl.full((1024,), arg4, tl.float32)
        v27 = libdevice.fast_dividef(v25, v26)
        v28 = libdevice.nearbyint(v27)
        v29 = tl.full((1024,), v4, tl.float32)
        v30 = v28 < v29
        v31 = tl.where(v30, v29, v28)
        v32 = tl.full((1024,), v5, tl.float32)
        v33 = v31 > v32
        v34 = tl.where(v33, v32, v31)
        v35 = v34.to(tl.int8)
        v36 = arg1 + v23
        tl.store(v36, v35, mask=v17)

def launch_hecbench_master_quant_vllm_static_scaled_f32(arg0, arg1, arg2, arg3, arg4):
    v0 = int(arg3)
    grid = (v0,)
    launch_hecbench_master_quant_vllm_static_scaled_f32_kernel[grid](arg0, arg1, arg2, arg3, arg4, BLOCK=128)

