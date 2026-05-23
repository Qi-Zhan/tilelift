import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")

@T.prim_func
def launch_hecbench_master_winograd_conv2d_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.int32, arg4: T.int32):
    with T.Kernel(16, 64, threads=256) as (block_x, block_y):
        v0 = 1022
        v1 = 65408
        v2 = 2044
        v3 = -1022
        v4 = 32
        v5 = 12
        v6 = 3
        v7 = 1
        v8 = 8
        v9 = 1024
        v10 = 65536
        v11 = 2048
        v12 = 4
        v13 = 16
        v14 = 128
        v15 = -1024
        v16 = 64
        v17 = 2
        v18 = 0
        v19 = 8
        v20 = 2
        v21 = 1024
        v22 = 0.0
        v23 = 1022
        v24 = True
        v25 = block_x
        v26 = T.cast(v25, T.int32)
        v27 = block_y
        v28 = T.cast(v27, T.int32)
        v29 = T.cast(arg3, T.int32)
        v30 = T.cast(arg4, T.int32)
        v31 = v27 * v19
        v32 = T.alloc_shared((1024,), T.float32)
        v33 = T.alloc_shared((2048,), T.float32)
        v34 = T.alloc_shared((4096,), T.float32)
        v35 = T.alloc_shared((4096,), T.float32)
        v36 = T.alloc_shared((4096,), T.float32)
        for v38 in T.serial(0, 4):
            for v39 in T.serial(0, 4):
                v41 = v26 * v16
                v42 = v29 * v17
                v45 = T.cast(v39, T.int32)
                v50 = v38 * v12
                # v51 = ptr(v36, _129)
                for i0, i1 in T.Parallel(32, 8):
                    if (T.if_then_else(((0) <= ((((((((0 + i0))) * (2)) + (v41)) + (v38)) + (v42)) + (-1024))), (True), ((((((v31) + (T.cast((((0 + i1))), T.int32))) + (arg4)) * (2)) + (v45)) >= (1024)))):
                        v36[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v50)) + (v39))] = (0.0)
                v54 = v26 * v10
                v55 = v38 * v9
                v56 = v28 * v13
                v57 = v29 * v11
                v58 = v30 * v17
                # v59 = ptr(arg0, _152)
                for i0, i1 in T.Parallel(32, 8):
                    if ((T.if_then_else(((0) <= ((((((((0 + i0))) * (2)) + (v41)) + (v38)) + (v42)) + (-1024))), (True), ((((((v31) + (T.cast((((0 + i1))), T.int32))) + (arg4)) * (2)) + (v45)) >= (1024)))) != (True)):
                        v36[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v50)) + (v39))] = (T.if_then_else(((T.if_then_else(((0) <= ((((((((0 + i0))) * (2)) + (v41)) + (v38)) + (v42)) + (-1024))), (True), ((((((v31) + (T.cast((((0 + i1))), T.int32))) + (arg4)) * (2)) + (v45)) >= (1024)))) != (True)), arg0[(((((((((((0 + i0))) * (2048)) + ((((0 + i1))) * (2))) + (v54)) + (v55)) + (v39)) + (v56)) + (v57)) + (v58))], 0))
        for v60 in T.serial(0, 4):
            # v63 = ptr(v36, _105)
            # v65 = ptr(v36, _109)
            v66 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v66[i0, i1] = v36[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60)) + (8))]
            # v67 = ptr(v35, _105)
            for i0, i1 in T.Parallel(32, 8):
                v35[((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60))] = ((v36[((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60))]) - v66[i0, i1])
            # v69 = ptr(v36, _115)
            v70 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v70[i0, i1] = v36[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60)) + (4))]
            # v71 = ptr(v35, _115)
            for i0, i1 in T.Parallel(32, 8):
                v35[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60)) + (4))] = (v70[i0, i1] + v66[i0, i1])
            # v72 = ptr(v35, _109)
            for i0, i1 in T.Parallel(32, 8):
                v35[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60)) + (8))] = ((-v70[i0, i1]) + v66[i0, i1])
            # v74 = ptr(v36, _124)
            # v75 = ptr(v35, _124)
            for i0, i1 in T.Parallel(32, 8):
                v35[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60)) + (12))] = (v70[i0, i1] - (v36[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v60)) + (12))]))
        for v76 in T.serial(0, 4):
            v79 = v76 * v12
            # v80 = ptr(v35, _106)
            # v82 = ptr(v35, _110)
            v83 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v83[i0, i1] = v35[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79)) + (2))]
            # v84 = ptr(v34, _106)
            for i0, i1 in T.Parallel(32, 8):
                v34[((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79))] = ((v35[((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79))]) - v83[i0, i1])
            # v86 = ptr(v35, _116)
            v87 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v87[i0, i1] = v35[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79)) + (1))]
            # v88 = ptr(v34, _116)
            for i0, i1 in T.Parallel(32, 8):
                v34[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79)) + (1))] = (v87[i0, i1] + v83[i0, i1])
            # v89 = ptr(v34, _110)
            for i0, i1 in T.Parallel(32, 8):
                v34[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79)) + (2))] = ((-v87[i0, i1]) + v83[i0, i1])
            # v91 = ptr(v35, _125)
            # v92 = ptr(v34, _125)
            for i0, i1 in T.Parallel(32, 8):
                v34[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79)) + (3))] = (v87[i0, i1] - (v35[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v79)) + (3))]))
        for v93 in T.serial(0, 4):
            # v96 = ptr(v34, _105)
            # v97 = ptr(arg1, v93)
            v98 = arg1[v93]
            # v100 = ptr(v34, _113)
            v101 = v93 + v12
            # v102 = ptr(arg1, v101)
            v103 = arg1[v101]
            v104 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v104[i0, i1] = (v34[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v93)) + (4))]) * (v103)
            # v106 = ptr(v34, _123)
            v107 = v93 + v8
            # v108 = ptr(arg1, v107)
            v109 = arg1[v107]
            v110 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v110[i0, i1] = (v34[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v93)) + (8))]) * (v109)
            # v112 = ptr(v33, _136)
            for i0, i1 in T.Parallel(32, 8):
                v33[((((((0 + i0))) * (64)) + ((((0 + i1))) * (8))) + (v93))] = ((((v34[((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v93))]) * (v98)) + v104[i0, i1]) + v110[i0, i1])
            # v114 = ptr(v34, _140)
            v115 = v93 + v5
            # v116 = ptr(arg1, v115)
            v117 = arg1[v115]
            # v118 = ptr(v33, _149)
            for i0, i1 in T.Parallel(32, 8):
                v33[(((((((0 + i0))) * (64)) + ((((0 + i1))) * (8))) + (v93)) + (4))] = ((v104[i0, i1] - v110[i0, i1]) - ((v34[(((((((0 + i0))) * (128)) + ((((0 + i1))) * (16))) + (v93)) + (12))]) * (v117)))
        for v119 in T.serial(0, 2):
            v122 = v119 * v12
            # v123 = ptr(v33, _106)
            # v125 = ptr(v33, _110)
            v126 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v126[i0, i1] = v33[(((((((0 + i0))) * (64)) + ((((0 + i1))) * (8))) + (v122)) + (1))]
            # v128 = ptr(v33, _115)
            v129 = T.alloc_fragment((32, 8), T.float32)
            for i0, i1 in T.Parallel(32, 8):
                v129[i0, i1] = v33[(((((((0 + i0))) * (64)) + ((((0 + i1))) * (8))) + (v122)) + (2))]
            v132 = v119 * v17
            # v133 = ptr(v32, _126)
            for i0, i1 in T.Parallel(32, 8):
                v32[((((((0 + i0))) * (32)) + ((((0 + i1))) * (4))) + (v132))] = (((v33[((((((0 + i0))) * (64)) + ((((0 + i1))) * (8))) + (v122))]) + v126[i0, i1]) + v129[i0, i1])
            # v135 = ptr(v33, _130)
            # v136 = ptr(v32, _134)
            for i0, i1 in T.Parallel(32, 8):
                v32[(((((((0 + i0))) * (32)) + ((((0 + i1))) * (4))) + (v132)) + (1))] = ((v126[i0, i1] - v129[i0, i1]) - (v33[(((((((0 + i0))) * (64)) + ((((0 + i1))) * (8))) + (v122)) + (3))]))
        # v142 = ptr(arg2, _65)
        # v145 = ptr(v32, _74)
        for i0, i1, i2, i3 in T.Parallel(32, 8, 2, 2):
            if ((T.if_then_else(((0) <= ((((((((((((0 + i0))))))) * (2)) + ((v26) * (64))) + ((v29) * (2))) + (((((0 + i3)))))) + (-1022))), (True), ((((((((((v31) + (T.cast((((0 + i1))), T.int32))) + (arg4)) * (2)))))) + (T.cast(((((((0 + i2)))))), T.int32))) >= (1022)))) != (True)):
                arg2[(((((((((((((((0 + i0))))))) * (2044)) + ((((((((0 + i1))))))) * (2))) + ((v26) * (65408))) + ((v28) * (16))) + ((v29) * (2044))) + ((v30) * (2))) + ((((((0 + i2))))))) + ((((((0 + i3))))) * (1022)))] = (T.if_then_else(((T.if_then_else(((0) <= ((((((((((((0 + i0))))))) * (2)) + ((v26) * (64))) + ((v29) * (2))) + (((((0 + i3)))))) + (-1022))), (True), ((((((((((v31) + (T.cast((((0 + i1))), T.int32))) + (arg4)) * (2)))))) + (T.cast(((((((0 + i2)))))), T.int32))) >= (1022)))) != (True)), v32[(((((((((((0 + i0))))))) * (32)) + ((((((((0 + i1))))))) * (4))) + ((((((0 + i2))))))) + ((((((0 + i3))))) * (2)))], 0))

_compiled_launch_hecbench_master_winograd_conv2d_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_winograd_conv2d_f32
    if _compiled_launch_hecbench_master_winograd_conv2d_f32 is None:
        _compiled_launch_hecbench_master_winograd_conv2d_f32 = tilelang.compile(launch_hecbench_master_winograd_conv2d_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_winograd_conv2d_f32(*args)

