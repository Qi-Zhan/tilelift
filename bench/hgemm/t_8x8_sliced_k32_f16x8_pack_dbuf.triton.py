import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hgemm_t_8x8_sliced_k32_f16x8_pack_dbuf_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 128
    v1 = 0.0
    v2 = -1
    v3 = 8
    v4 = 2
    v5 = 3
    v6 = 4
    v7 = 5
    v8 = 6
    v9 = 7
    v10 = 0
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
    v25 = tl.full((16, 16), v1, tl.float32)
    v26 = tl.expand_dims(v25, 2)
    v27 = tl.expand_dims(v26, 3)
    v28 = tl.broadcast_to(v27, (16, 16, 8, 8))
    v29 = v16 * v0
    v30 = v29 - v17
    v31 = v30 >= v10
    v32 = v19 >= arg4
    v33 = v30 < v10
    v34 = v33 & v32
    v35 = v31 | v34
    v36 = v35 ^ v2
    v37 = tl.full((16, 16), v3, tl.int32)
    for v38 in range(0, 8):
        v39 = tl.full((16, 16), v36, tl.int1)
        # unsupported for op: %26 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v40 = _26.to(tl.float16)
        v41 = v22 * v37
        v42 = v14 * v0
        v43 = tl.full((16, 16), v42, tl.int32)
        v44 = v41 + v43
        v45 = v24 * v37
        v46 = tl.full((16, 16), v38, tl.int32)
        v47 = v46 + v45
        v48 = tl.full((16, 16), v29, tl.int32)
        v49 = v47 + v48
        v50 = tl.full((16, 16), v18, tl.int32)
        v51 = v49 * v50
        v52 = v44 + v51
        v53 = arg2 + v52
        tl.store(v53, v40, mask=v39)
        # unsupported for op: %41 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v54 = _41.to(tl.float16)
        v55 = tl.full((16, 16), v11, tl.int32)
        v56 = v52 + v55
        v57 = arg2 + v56
        tl.store(v57, v54, mask=v39)
        # unsupported for op: %46 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v58 = _46.to(tl.float16)
        v59 = tl.full((16, 16), v4, tl.int32)
        v60 = v52 + v59
        v61 = arg2 + v60
        tl.store(v61, v58, mask=v39)
        # unsupported for op: %51 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v62 = _51.to(tl.float16)
        v63 = tl.full((16, 16), v5, tl.int32)
        v64 = v52 + v63
        v65 = arg2 + v64
        tl.store(v65, v62, mask=v39)
        # unsupported for op: %56 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v66 = _56.to(tl.float16)
        v67 = tl.full((16, 16), v6, tl.int32)
        v68 = v52 + v67
        v69 = arg2 + v68
        tl.store(v69, v66, mask=v39)
        # unsupported for op: %61 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v70 = _61.to(tl.float16)
        v71 = tl.full((16, 16), v7, tl.int32)
        v72 = v52 + v71
        v73 = arg2 + v72
        tl.store(v73, v70, mask=v39)
        # unsupported for op: %66 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v74 = _66.to(tl.float16)
        v75 = tl.full((16, 16), v8, tl.int32)
        v76 = v52 + v75
        v77 = arg2 + v76
        tl.store(v77, v74, mask=v39)
        # unsupported for op: %71 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v78 = _71.to(tl.float16)
        v79 = tl.full((16, 16), v9, tl.int32)
        v80 = v52 + v79
        v81 = arg2 + v80
        tl.store(v81, v78, mask=v39)

def launch_hgemm_t_8x8_sliced_k32_f16x8_pack_dbuf(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_hgemm_t_8x8_sliced_k32_f16x8_pack_dbuf_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

