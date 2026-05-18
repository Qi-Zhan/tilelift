import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

@triton.jit
def launch_sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf_offset_kernel(arg0, arg1, arg2, arg3, arg4, arg5, BLOCK: tl.constexpr):
    v0 = 7
    v1 = 6
    v2 = 5
    v3 = 4
    v4 = 0
    v5 = 4
    v6 = 128
    v7 = 1
    v8 = 3
    v9 = 2
    v10 = 2
    v11 = 64
    v12 = 0.0
    v13 = 8
    v14 = tl.program_id(0)
    v15 = tl.program_id(1)
    v16 = v15 * v6
    v17 = v14 * v6
    v18 = v16 + v11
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
    v30 = tl.full((16, 16), v10, tl.int32)
    v31 = tl.full((16, 16), v16, tl.int32)
    v32 = tl.full((16, 16), v17, tl.int32)
    v33 = tl.full((16, 16), arg4, tl.int32)
    v34 = tl.full((16, 16), v3, tl.int32)
    v35 = tl.full((16, 16), v5, tl.int64)
    v36 = tl.full((16, 16), v13, tl.int32)
    v37 = v25 * v36
    v38 = v37 // v30
    v39 = tl.full((16, 16), v11, tl.int32)
    v40 = v24 * v36
    v41 = v40 // v30
    v42 = v31 + v38
    v43 = v32 + v41
    for v44 in range(0, 4):
        v45 = v44
        v46 = tl.full((16, 16), v45, tl.int32)
        v47 = v42 + v46
        v48 = v47 * v33
        v49 = v48 + v43
        v50 = v49
        v51 = v50 * v34
        v52 = v51
        v53 = v52 // v35
        v54 = arg2 + v53
        # unsupported for op: %42 = tt.extract %15[%arg6, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v54, _42)
        # unsupported for op: %43 = tt.extract %15[%arg6, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v55 = v54 + v7
        tl.store(v55, _43)
        # unsupported for op: %45 = tt.extract %15[%arg6, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v56 = v54 + v9
        tl.store(v56, _45)
        # unsupported for op: %47 = tt.extract %15[%arg6, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v57 = v54 + v8
        tl.store(v57, _47)
        v58 = v49 + v39
        v59 = v58
        v60 = v59 * v34
        v61 = v60
        v62 = v61 // v35
        v63 = arg2 + v62
        # unsupported for op: %55 = tt.extract %15[%arg6, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v63, _55)
        # unsupported for op: %56 = tt.extract %15[%arg6, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v64 = v63 + v7
        tl.store(v64, _56)
        # unsupported for op: %58 = tt.extract %15[%arg6, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v65 = v63 + v9
        tl.store(v65, _58)
        # unsupported for op: %60 = tt.extract %15[%arg6, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v66 = v63 + v8
        tl.store(v66, _60)
    v67 = tl.full((16, 16), v18, tl.int32)
    v68 = v67 + v38
    for v69 in range(0, 4):
        v70 = v69
        v71 = tl.full((16, 16), v70, tl.int32)
        v72 = v68 + v71
        v73 = v72 * v33
        v74 = v73 + v43
        v75 = v74
        v76 = v75 * v34
        v77 = v76
        v78 = v77 // v35
        v79 = arg2 + v78
        # unsupported for op: %42 = affine.apply affine_map<()[s0] -> (s0 + 4)>()[%arg6]
        # unsupported for op: %43 = tt.extract %15[%42, %c0] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v79, _43)
        # unsupported for op: %44 = tt.extract %15[%42, %c1] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v80 = v79 + v7
        tl.store(v80, _44)
        # unsupported for op: %46 = tt.extract %15[%42, %c2] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v81 = v79 + v9
        tl.store(v81, _46)
        # unsupported for op: %48 = tt.extract %15[%42, %c3] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v82 = v79 + v8
        tl.store(v82, _48)
        v83 = v74 + v39
        v84 = v83
        v85 = v84 * v34
        v86 = v85
        v87 = v86 // v35
        v88 = arg2 + v87
        # unsupported for op: %56 = tt.extract %15[%42, %c4] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        tl.store(v88, _56)
        # unsupported for op: %57 = tt.extract %15[%42, %c5] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v89 = v88 + v7
        tl.store(v89, _57)
        # unsupported for op: %59 = tt.extract %15[%42, %c6] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v90 = v88 + v9
        tl.store(v90, _59)
        # unsupported for op: %61 = tt.extract %15[%42, %c7] : tensor<16x16x8x8xf32> -> tensor<16x16xf32>
        v91 = v88 + v8
        tl.store(v91, _61)

def launch_sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf_offset(arg0, arg1, arg2, arg3, arg4, arg5):
    v0 = 127
    v1 = 128
    v2 = arg4 + v0
    v3 = v2 // v1
    v4 = arg3 + v0
    v5 = v4 // v1
    v6 = int(v3)
    v7 = int(v5)
    grid = (v6, v7)
    launch_sgemm_t_8x8_sliced_k_f32x4_bcf_dbuf_offset_kernel[grid](arg0, arg1, arg2, arg3, arg4, arg5, BLOCK=128)

