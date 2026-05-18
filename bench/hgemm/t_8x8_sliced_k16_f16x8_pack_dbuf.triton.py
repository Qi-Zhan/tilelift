import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_hgemm_t_8x8_sliced_k16_f16x8_pack_dbuf_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 0
    v1 = 128
    v2 = 0.0
    v3 = -1
    v4 = 8
    v5 = 2
    v6 = 3
    v7 = 4
    v8 = 5
    v9 = 6
    v10 = 7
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
    v25 = tl.full((16, 16), v2, tl.float32)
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
    v36 = v35 ^ v3
    v37 = tl.full((16, 16), v4, tl.int32)
    v38 = v22 * v37
    v39 = v14 * v1
    v40 = tl.full((16, 16), v39, tl.int32)
    v41 = v38 + v40
    v42 = tl.full((16, 16), v18, tl.int32)
    v43 = tl.full((16, 16), v36, tl.int1)
    v44 = tl.full((16, 16), v11, tl.int32)
    v45 = tl.full((16, 16), v5, tl.int32)
    v46 = tl.full((16, 16), v6, tl.int32)
    v47 = tl.full((16, 16), v7, tl.int32)
    v48 = tl.full((16, 16), v8, tl.int32)
    v49 = tl.full((16, 16), v9, tl.int32)
    v50 = tl.full((16, 16), v10, tl.int32)
    v51 = v24 * v37
    for v52 in range(0, 8):
        # unsupported for op: %39 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v53 = _39.to(tl.float16)
        v54 = tl.full((16, 16), v52, tl.int32)
        v55 = v54 + v51
        v56 = tl.full((16, 16), v29, tl.int32)
        v57 = v55 + v56
        v58 = v57 * v42
        v59 = v41 + v58
        v60 = arg2 + v59
        tl.store(v60, v53, mask=v43)
        # unsupported for op: %48 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v61 = _48.to(tl.float16)
        v62 = v59 + v44
        v63 = arg2 + v62
        tl.store(v63, v61, mask=v43)
        # unsupported for op: %52 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v64 = _52.to(tl.float16)
        v65 = v59 + v45
        v66 = arg2 + v65
        tl.store(v66, v64, mask=v43)
        # unsupported for op: %56 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v67 = _56.to(tl.float16)
        v68 = v59 + v46
        v69 = arg2 + v68
        tl.store(v69, v67, mask=v43)
        # unsupported for op: %60 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v70 = _60.to(tl.float16)
        v71 = v59 + v47
        v72 = arg2 + v71
        tl.store(v72, v70, mask=v43)
        # unsupported for op: %64 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v73 = _64.to(tl.float16)
        v74 = v59 + v48
        v75 = arg2 + v74
        tl.store(v75, v73, mask=v43)
        # unsupported for op: %68 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v76 = _68.to(tl.float16)
        v77 = v59 + v49
        v78 = arg2 + v77
        tl.store(v78, v76, mask=v43)
        # unsupported for op: %72 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v79 = _72.to(tl.float16)
        v80 = v59 + v50
        v81 = arg2 + v80
        tl.store(v81, v79, mask=v43)

def launch_hgemm_t_8x8_sliced_k16_f16x8_pack_dbuf(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 128
    v1 = 127
    v2 = arg4 + v1
    v3 = v2 // v0
    v4 = arg3 + v1
    v5 = v4 // v0
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_hgemm_t_8x8_sliced_k16_f16x8_pack_dbuf_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

