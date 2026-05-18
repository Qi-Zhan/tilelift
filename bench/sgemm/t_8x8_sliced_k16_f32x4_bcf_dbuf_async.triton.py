import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 7
    v1 = 6
    v2 = 5
    v3 = 4
    v4 = 0
    v5 = 3
    v6 = 2
    v7 = 4
    v8 = 128
    v9 = 1
    v10 = 64
    v11 = 2
    v12 = 0.0
    v13 = 8
    v14 = tl.program_id(0)
    v15 = tl.program_id(1)
    v16 = v15 * v8
    v17 = v14 * v8
    v18 = v16 + v10
    v19 = tl.arange(0, 16)
    v20 = tl.expand_dims(v19, 1)
    v21 = tl.broadcast_to(v20, (16, 16))
    v22 = tl.expand_dims(v19, 0)
    v23 = tl.broadcast_to(v22, (16, 16))
    v24 = v21
    v25 = v23
    v26 = tl.full((16, 16), v12, tl.float32)
    v27 = tl.expand_dims(v26, 2)
    v28 = tl.expand_dims(v27, 3)
    v29 = tl.broadcast_to(v28, (16, 16, 8, 8))
    v30 = tl.full((16, 16), v11, tl.int32)
    v31 = tl.full((16, 16), v13, tl.int32)
    v32 = tl.full((16, 16), v16, tl.int32)
    v33 = tl.full((16, 16), v17, tl.int32)
    v34 = tl.full((16, 16), arg4, tl.int32)
    v35 = v25 * v31
    v36 = v35 // v30
    v37 = tl.full((16, 16), v3, tl.int32)
    v38 = tl.full((16, 16), v10, tl.int32)
    v39 = v24 * v31
    v40 = v39 // v30
    v41 = v32 + v36
    v42 = v33 + v40
    for v43 in range(0, 4):
        v44 = v43
        v45 = tl.full((16, 16), v44, tl.int32)
        v46 = v41 + v45
        v47 = v46 * v34
        v48 = v47 + v42
        v49 = v48
        v50 = v49 * v37
        v51 = v50
        v52 = tl.full((16, 16), v7, tl.int64)
        v53 = v51 // v52
        v54 = arg2 + v53
        # unsupported for op: %42 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v54, _42)
        # unsupported for op: %43 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v55 = v54 + v9
        tl.store(v55, _43)
        # unsupported for op: %45 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v56 = v54 + v6
        tl.store(v56, _45)
        # unsupported for op: %47 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v57 = v54 + v5
        tl.store(v57, _47)
        v58 = v48 + v38
        v59 = v58
        v60 = v59 * v37
        v61 = v60
        v62 = v61 // v52
        v63 = arg2 + v62
        # unsupported for op: %55 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v63, _55)
        # unsupported for op: %56 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v64 = v63 + v9
        tl.store(v64, _56)
        # unsupported for op: %58 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v65 = v63 + v6
        tl.store(v65, _58)
        # unsupported for op: %60 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v66 = v63 + v5
        tl.store(v66, _60)
    v67 = tl.full((16, 16), v18, tl.int32)
    v68 = v67 + v36
    for v69 in range(0, 4):
        v70 = v69
        v71 = tl.full((16, 16), v70, tl.int32)
        v72 = v68 + v71
        v73 = v72 * v34
        v74 = v73 + v42
        v75 = v74
        v76 = v75 * v37
        v77 = v76
        v78 = tl.full((16, 16), v7, tl.int64)
        v79 = v77 // v78
        v80 = arg2 + v79
        # unsupported for op: %42 = affine.apply affine_map<()[s0] -> (s0 + 4)>()[%arg6]
        # unsupported for op: %43 = tt.extract %15[%42, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v80, _43)
        # unsupported for op: %44 = tt.extract %15[%42, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v81 = v80 + v9
        tl.store(v81, _44)
        # unsupported for op: %46 = tt.extract %15[%42, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v82 = v80 + v6
        tl.store(v82, _46)
        # unsupported for op: %48 = tt.extract %15[%42, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v83 = v80 + v5
        tl.store(v83, _48)
        v84 = v74 + v38
        v85 = v84
        v86 = v85 * v37
        v87 = v86
        v88 = v87 // v78
        v89 = arg2 + v88
        # unsupported for op: %56 = tt.extract %15[%42, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v89, _56)
        # unsupported for op: %57 = tt.extract %15[%42, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v90 = v89 + v9
        tl.store(v90, _57)
        # unsupported for op: %59 = tt.extract %15[%42, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v91 = v89 + v6
        tl.store(v91, _59)
        # unsupported for op: %61 = tt.extract %15[%42, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v92 = v89 + v5
        tl.store(v92, _61)

def launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 127
    v1 = 128
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_sgemm_t_8x8_sliced_k16_f32x4_bcf_dbuf_async_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

