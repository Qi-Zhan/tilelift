import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 0
    v1 = 128
    v2 = 6
    v3 = 5
    v4 = 4
    v5 = 0.0
    v6 = -1
    v7 = 8
    v8 = 7
    v9 = 2
    v10 = 3
    v11 = 1
    v12 = 128
    v13 = tl.program_id(0)
    v14 = v13
    v15 = tl.program_id(1)
    v16 = v15
    v17 = arg3
    v18 = arg4
    v19 = v13 * v12
    v20 = tl.arange(0, 16)
    v21 = tl.expand_dims(v20, 1)
    v22 = tl.broadcast_to(v21, (16, 16))
    v23 = tl.expand_dims(v20, 0)
    v24 = tl.broadcast_to(v23, (16, 16))
    v25 = tl.full((16, 16), v5, tl.float32)
    v26 = tl.expand_dims(v25, 2)
    v27 = tl.expand_dims(v26, 3)
    v28 = tl.broadcast_to(v27, (16, 16, 8, 8))
    v29 = v16 * v1
    v30 = v29 - v17
    v31 = v30 >= v0
    v32 = v19 >= arg4
    v33 = v30 < v0
    v34 = v33 & v32
    v35 = v31 | v34
    v36 = v35 ^ v6
    v37 = tl.full((16, 16), v36, tl.int1)
    v38 = tl.full((16, 16), v11, tl.int32)
    v39 = tl.full((16, 16), v9, tl.int32)
    v40 = tl.full((16, 16), v10, tl.int32)
    for v41 in range(0, 8):
        # unsupported for op: %28 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v42 = _28.to(tl.float16)
        v43 = tl.full((16, 16), v7, tl.int32)
        v44 = v22 * v43
        v45 = v14 * v1
        v46 = tl.full((16, 16), v45, tl.int32)
        v47 = v44 + v46
        v48 = v24 * v43
        v49 = tl.full((16, 16), v41, tl.int32)
        v50 = v49 + v48
        v51 = tl.full((16, 16), v29, tl.int32)
        v52 = v50 + v51
        v53 = tl.full((16, 16), v18, tl.int32)
        v54 = v52 * v53
        v55 = v47 + v54
        v56 = arg2 + v55
        tl.store(v56, v42, mask=v37)
        # unsupported for op: %44 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v57 = _44.to(tl.float16)
        v58 = v55 + v38
        v59 = arg2 + v58
        tl.store(v59, v57, mask=v37)
        # unsupported for op: %48 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v60 = _48.to(tl.float16)
        v61 = v55 + v39
        v62 = arg2 + v61
        tl.store(v62, v60, mask=v37)
        # unsupported for op: %52 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v63 = _52.to(tl.float16)
        v64 = v55 + v40
        v65 = arg2 + v64
        tl.store(v65, v63, mask=v37)
        # unsupported for op: %56 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v66 = _56.to(tl.float16)
        v67 = tl.full((16, 16), v4, tl.int32)
        v68 = v55 + v67
        v69 = arg2 + v68
        tl.store(v69, v66, mask=v37)
        # unsupported for op: %61 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v70 = _61.to(tl.float16)
        v71 = tl.full((16, 16), v3, tl.int32)
        v72 = v55 + v71
        v73 = arg2 + v72
        tl.store(v73, v70, mask=v37)
        # unsupported for op: %66 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v74 = _66.to(tl.float16)
        v75 = tl.full((16, 16), v2, tl.int32)
        v76 = v55 + v75
        v77 = arg2 + v76
        tl.store(v77, v74, mask=v37)
        # unsupported for op: %71 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v78 = _71.to(tl.float16)
        v79 = tl.full((16, 16), v8, tl.int32)
        v80 = v55 + v79
        v81 = arg2 + v80
        tl.store(v81, v78, mask=v37)

def launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_hgemm_t_8x8_sliced_k_f16x8_pack_bcf_dbuf_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

