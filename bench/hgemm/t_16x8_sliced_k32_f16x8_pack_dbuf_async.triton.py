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
def launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 128
    v1 = 16
    v2 = 16
    v3 = 15
    v4 = 0.0
    v5 = tl.program_id(0)
    v6 = tl.program_id(1)
    v7 = v5
    v8 = v6
    v9 = arg4
    v10 = arg5
    v11 = tl.full((128, 128), v4, tl.float32)
    v12 = arg5 + v3
    v13 = v12 // v2
    v14 = v13
    v16 = v11
    for v15 in range(0, v14):
        v17 = v15 * v1
        v18 = tl.arange(0, 128)
        v19 = tl.expand_dims(v18, 1)
        v20 = tl.broadcast_to(v19, (128, 16))
        v21 = tl.arange(0, 16)
        v22 = tl.expand_dims(v21, 0)
        v23 = tl.broadcast_to(v22, (128, 16))
        v24 = tl.expand_dims(v21, 1)
        v25 = tl.broadcast_to(v24, (16, 128))
        v26 = tl.expand_dims(v18, 0)
        v27 = tl.broadcast_to(v26, (16, 128))
        v28 = v8 * v0
        v29 = v7 * v0
        v30 = tl.full((128, 16), v28, tl.int32)
        v31 = v20 + v30
        v32 = tl.full((128, 16), v17, tl.int32)
        v33 = v23 + v32
        v34 = tl.full((128, 16), v10, tl.int32)
        v35 = v31 * v34
        v36 = v35 + v33
        v37 = tl.full((16, 128), v17, tl.int32)
        v38 = v25 + v37
        v39 = tl.full((16, 128), v29, tl.int32)
        v40 = v27 + v39
        v41 = tl.full((16, 128), v9, tl.int32)
        v42 = v38 * v41
        v43 = v42 + v40
        v44 = arg0 + v36
        v45 = tl.load(v44)
        v46 = arg1 + v43
        v47 = tl.load(v46)
        v48 = tl.dot(v45, v47, v16, input_precision="ieee")
        v16 = v48
    v49 = tl.arange(0, 128)
    v50 = tl.expand_dims(v49, 1)
    v51 = tl.broadcast_to(v50, (128, 128))
    v52 = tl.expand_dims(v49, 0)
    v53 = tl.broadcast_to(v52, (128, 128))
    v54 = v8 * v0
    v55 = v7 * v0
    v56 = tl.full((128, 128), v54, tl.int32)
    v57 = v51 + v56
    v58 = tl.full((128, 128), v55, tl.int32)
    v59 = v53 + v58
    v60 = tl.full((128, 128), v9, tl.int32)
    v61 = v57 * v60
    v62 = v61 + v59
    v63 = arg2 + v62
    v64 = v16.to(tl.float16)
    tl.store(v63, v64)

def launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_hgemm_t_16x8_sliced_k32_f16x8_pack_dbuf_async_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

