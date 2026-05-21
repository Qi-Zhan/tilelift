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
def launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 256
    v1 = 128
    v2 = 16
    v3 = 16
    v4 = 15
    v5 = 0.0
    v6 = tl.program_id(0)
    v7 = tl.program_id(1)
    v8 = v6
    v9 = v7
    v10 = arg4
    v11 = arg5
    v12 = tl.full((128, 256), v5, tl.float32)
    v13 = arg5 + v4
    v14 = v13 // v3
    v15 = v14
    v17 = v12
    for v16 in range(0, v15):
        v18 = v16 * v2
        v19 = tl.arange(0, 128)
        v20 = tl.expand_dims(v19, 1)
        v21 = tl.broadcast_to(v20, (128, 16))
        v22 = tl.arange(0, 16)
        v23 = tl.expand_dims(v22, 0)
        v24 = tl.broadcast_to(v23, (128, 16))
        v25 = tl.expand_dims(v22, 1)
        v26 = tl.broadcast_to(v25, (16, 256))
        v27 = tl.arange(0, 256)
        v28 = tl.expand_dims(v27, 0)
        v29 = tl.broadcast_to(v28, (16, 256))
        v30 = v9 * v1
        v31 = v8 * v0
        v32 = tl.full((128, 16), v30, tl.int32)
        v33 = v21 + v32
        v34 = tl.full((128, 16), v18, tl.int32)
        v35 = v24 + v34
        v36 = tl.full((128, 16), v11, tl.int32)
        v37 = v33 * v36
        v38 = v37 + v35
        v39 = tl.full((16, 256), v18, tl.int32)
        v40 = v26 + v39
        v41 = tl.full((16, 256), v31, tl.int32)
        v42 = v29 + v41
        v43 = tl.full((16, 256), v10, tl.int32)
        v44 = v40 * v43
        v45 = v44 + v42
        v46 = arg0 + v38
        v47 = tl.load(v46)
        v48 = arg1 + v45
        v49 = tl.load(v48)
        v50 = tl.dot(v47, v49, v17, input_precision="ieee")
        v17 = v50
    v51 = tl.arange(0, 128)
    v52 = tl.expand_dims(v51, 1)
    v53 = tl.broadcast_to(v52, (128, 256))
    v54 = tl.arange(0, 256)
    v55 = tl.expand_dims(v54, 0)
    v56 = tl.broadcast_to(v55, (128, 256))
    v57 = v9 * v1
    v58 = v8 * v0
    v59 = tl.full((128, 256), v57, tl.int32)
    v60 = v53 + v59
    v61 = tl.full((128, 256), v58, tl.int32)
    v62 = v56 + v61
    v63 = tl.full((128, 256), v10, tl.int32)
    v64 = v60 * v63
    v65 = v64 + v62
    v66 = arg2 + v65
    tl.store(v66, v17)

def launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 127
    v1 = 255
    v2 = 256
    v3 = 128
    v4 = arg4 + v1
    v5 = v4 // v2
    v6 = arg3 + v0
    v7 = v6 // v3
    v8 = int(v5)
    v9 = int(v7)
    grid = (v8, v9)
    launch_sgemm_t_8x16_sliced_k16_f32x4_bcf_dbuf_async_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

