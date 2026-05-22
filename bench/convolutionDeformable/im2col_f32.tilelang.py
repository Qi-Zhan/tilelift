import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

# unsupported host function: modulated_deformable_im2col_cuda

# unsupported host function: _Z10GET_BLOCKSi

# unsupported host function: modulated_deformable_col2im_cuda

# unsupported host function: modulated_deformable_col2im_coord_cuda

D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")
D20_0 = T.dynamic("D20_0")

@T.prim_func
def launch_hecbench_master_deformable_im2col_f32(arg0: T.int32, arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32, arg6: T.int32, arg7: T.int32, arg8: T.int32, arg9: T.int32, arg10: T.int32, arg11: T.int32, arg12: T.int32, arg13: T.int32, arg14: T.int32, arg15: T.int32, arg16: T.int32, arg17: T.int32, arg18: T.int32, arg19: T.int32, arg20: T.Tensor((D20_0,), T.float32)):
    v0 = 0
    v1 = 1
    v2 = 511
    v3 = 512
    v4 = arg0 + v2
    v5 = T.truncdiv(v4, v3)
    v6 = T.cast(v5, T.int32)
    with T.Kernel(v6, threads=512) as block_x:
        v7 = 512
        v8 = 511
        v9 = 1
        v10 = 0
        v11 = -1.0
        v12 = 0.0
        v13 = 1
        v14 = 2
        v15 = -1
        v16 = 0
        v17 = 1.0
        v18 = block_x
        v19 = arg0 + v8
        v20 = T.truncdiv(v19, v7)
        v21 = T.cast(arg6, T.int32)
        v22 = v20 * v7
        v23 = T.cast(arg0, T.int32)
        v24 = T.cast(v22, T.int32)
        v25 = T.cast(arg7, T.int32)
        v26 = T.cast(arg4, T.float32)
        v27 = T.cast(arg5, T.float32)
        v28 = arg18 * arg19
        v29 = T.cast(v28, T.int32)
        v30 = arg5 + v15
        v31 = arg4 + v15
        v32 = v18 * v7
        # v34 = ptr(arg20, _63)
        v37 = T.alloc_fragment((512,), T.int32)
        for i0 in T.Parallel(512):
            v37[i0] = v34[i0]
        for v36 in T.serial(v10, v21, v9):
            v38 = T.cast(v36, T.int32)
            v39 = v38 * arg7
            v40 = v38 * arg12
            v42 = T.alloc_fragment((512,), T.int32)
            for i0 in T.Parallel(512):
                v42[i0] = v37[i0]
            for v41 in T.serial(v10, v25, v9):
                v43 = T.cast(v41, T.int32)
                v44 = v39 + v43
                v45 = v44 * v14
                v46 = v45 * arg18
                v47 = v45 + v13
                v48 = v47 * arg18
                v49 = v44 * arg18
                # v50 = ptr(arg2, _115)
                v51 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    if (((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)):
                        v51[i0] = arg2[((T.cast(((((v46) + (T.truncmod((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18)))) * (arg19)) + (T.truncmod((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19)))), T.int32)) + (T.cast(((((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg17)) + (T.truncdiv((T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg14)))) * (2)) * (arg6)) * (arg7)) * (arg18)) * (arg19)), T.int32)))]
                    else:
                        v51[i0] = 0
                # v52 = ptr(arg2, _119)
                v53 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    if (((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)):
                        v53[i0] = arg2[((T.cast(((((v48) + (T.truncmod((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18)))) * (arg19)) + (T.truncmod((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19)))), T.int32)) + (T.cast(((((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg17)) + (T.truncdiv((T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg14)))) * (2)) * (arg6)) * (arg7)) * (arg18)) * (arg19)), T.int32)))]
                    else:
                        v53[i0] = 0
                # v54 = ptr(arg3, _123)
                v55 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    v55[i0] = (T.cast(((((T.truncmod((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))) * (arg10)) - (arg8)) + (v40)), T.float32)) + v51[i0]
                v56 = v43 * arg13
                v57 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    v57[i0] = (T.cast(((((T.truncmod((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))) * (arg11)) - (arg9)) + (v56)), T.float32)) + v53[i0]
                v60 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    v60[i0] = v55[i0] - (T.cast((T.cast((T.floor(v55[i0])), T.int32)), T.float32))
                v61 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    v61[i0] = v57[i0] - (T.cast((T.cast((T.floor(v57[i0])), T.int32)), T.float32))
                v63 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    v63[i0] = (1.0) - v60[i0]
                v64 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    v64[i0] = (1.0) - v61[i0]
                # v66 = ptr(arg1, _168)
                v67 = T.alloc_fragment((512,), T.int32)
                for i0 in T.Parallel(512):
                    v67[i0] = (((T.cast(((T.cast((T.floor(v55[i0])), T.int32)) * (arg5)), T.int32)) + (T.cast((T.cast((T.floor(v57[i0])), T.int32)), T.int32))) + (T.cast((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg16)) + (T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16)))) * (arg4)) * (arg5)), T.int32)))
                v68 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    if (((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)) & ((v55[i0] > (-1.0)) & ((v57[i0] > (-1.0)) & ((v55[i0] < (v26)) & (v57[i0] < (v27)))))) & (((T.cast((T.floor(v55[i0])), T.int32)) >= (0)) & ((T.cast((T.floor(v57[i0])), T.int32)) >= (0)))):
                        v68[i0] = arg1[v67[i0]]
                    else:
                        v68[i0] = 0
                # v71 = ptr(arg1, _179)
                v72 = T.alloc_fragment((512,), T.int32)
                for i0 in T.Parallel(512):
                    v72[i0] = ((((T.cast(((T.cast((T.floor(v55[i0])), T.int32)) * (arg5)), T.int32)) + (T.cast((T.cast((T.floor(v57[i0])), T.int32)), T.int32))) + (1)) + (T.cast((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg16)) + (T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16)))) * (arg4)) * (arg5)), T.int32)))
                v73 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    if (((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)) & ((v55[i0] > (-1.0)) & ((v57[i0] > (-1.0)) & ((v55[i0] < (v26)) & (v57[i0] < (v27)))))) & (((T.cast((T.floor(v55[i0])), T.int32)) >= (0)) & (((T.cast((T.floor(v57[i0])), T.int32)) + (1)) <= (v30)))):
                        v73[i0] = arg1[v72[i0]]
                    else:
                        v73[i0] = 0
                # v74 = ptr(arg1, _188)
                v75 = T.alloc_fragment((512,), T.int32)
                for i0 in T.Parallel(512):
                    v75[i0] = (((T.cast((((T.cast((T.floor(v55[i0])), T.int32)) + (1)) * (arg5)), T.int32)) + (T.cast((T.cast((T.floor(v57[i0])), T.int32)), T.int32))) + (T.cast((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg16)) + (T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16)))) * (arg4)) * (arg5)), T.int32)))
                v76 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    if (((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)) & ((v55[i0] > (-1.0)) & ((v57[i0] > (-1.0)) & ((v55[i0] < (v26)) & (v57[i0] < (v27)))))) & ((((T.cast((T.floor(v55[i0])), T.int32)) + (1)) <= (v31)) & ((T.cast((T.floor(v57[i0])), T.int32)) >= (0)))):
                        v76[i0] = arg1[v75[i0]]
                    else:
                        v76[i0] = 0
                # v77 = ptr(arg1, _195)
                v78 = T.alloc_fragment((512,), T.int32)
                for i0 in T.Parallel(512):
                    v78[i0] = ((((T.cast((((T.cast((T.floor(v55[i0])), T.int32)) + (1)) * (arg5)), T.int32)) + (T.cast((T.cast((T.floor(v57[i0])), T.int32)), T.int32))) + (1)) + (T.cast((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg16)) + (T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16)))) * (arg4)) * (arg5)), T.int32)))
                v79 = T.alloc_fragment((512,), T.float32)
                for i0 in T.Parallel(512):
                    if (((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)) & ((v55[i0] > (-1.0)) & ((v57[i0] > (-1.0)) & ((v55[i0] < (v26)) & (v57[i0] < (v27)))))) & ((((T.cast((T.floor(v55[i0])), T.int32)) + (1)) <= (v31)) & (((T.cast((T.floor(v57[i0])), T.int32)) + (1)) <= (v30)))):
                        v79[i0] = arg1[v78[i0]]
                    else:
                        v79[i0] = 0
                # v80 = ptr(v42, v10)
                for i0 in T.Parallel(512):
                    if (((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)):
                        v42[v10] = ((T.if_then_else(((v55[i0] > (-1.0)) & ((v57[i0] > (-1.0)) & ((v55[i0] < (v26)) & (v57[i0] < (v27))))), (((((v63[i0] * v64[i0]) * (T.if_then_else((((T.cast((T.floor(v55[i0])), T.int32)) >= (0)) & ((T.cast((T.floor(v57[i0])), T.int32)) >= (0))), v68[i0], (0.0)))) + ((v63[i0] * v61[i0]) * (T.if_then_else((((T.cast((T.floor(v55[i0])), T.int32)) >= (0)) & (((T.cast((T.floor(v57[i0])), T.int32)) + (1)) <= (v30))), v73[i0], (0.0))))) + ((v60[i0] * v64[i0]) * (T.if_then_else(((((T.cast((T.floor(v55[i0])), T.int32)) + (1)) <= (v31)) & ((T.cast((T.floor(v57[i0])), T.int32)) >= (0))), v76[i0], (0.0))))) + ((v60[i0] * v61[i0]) * (T.if_then_else(((((T.cast((T.floor(v55[i0])), T.int32)) + (1)) <= (v31)) & (((T.cast((T.floor(v57[i0])), T.int32)) + (1)) <= (v30))), v79[i0], (0.0))))), (0.0))) * (T.if_then_else((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)), arg3[((T.cast(((((v49) + (T.truncmod((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18)))) * (arg19)) + (T.truncmod((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19)))), T.int32)) + (T.cast((((((((T.truncmod((T.truncdiv((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg15))) * (arg17)) + (T.truncdiv((T.truncmod((T.truncdiv((T.truncdiv((T.cast(((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (((0) // (v24)) * (v24))), T.int32)), (arg19))), (arg18))), (arg16))), (arg14)))) * (arg6)) * (arg7)) * (arg18)) * (arg19)), T.int32)))], 0)))
                # v81 = ptr(v42, v29)
                v82 = T.alloc_fragment((512,), T.int32)
                for i0 in T.Parallel(512):
                    v82[i0] = T.if_then_else((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)), v81[i0], v42[i0])
                for i0 in T.Parallel(512):
                    v42[i0] = v82[i0]
            v83 = T.alloc_fragment((512,), T.int32)
            for i0 in T.Parallel(512):
                v83[i0] = T.if_then_else((((T.cast(((v32) + (T.cast((0 + i0), T.int32))), T.int32)) + (0)) < (v23)), v42[i0], v37[i0])
            for i0 in T.Parallel(512):
                v37[i0] = v83[i0]

_compiled_launch_hecbench_master_deformable_im2col_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_deformable_im2col_f32
    if _compiled_launch_hecbench_master_deformable_im2col_f32 is None:
        _compiled_launch_hecbench_master_deformable_im2col_f32 = tilelang.compile(launch_hecbench_master_deformable_im2col_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_deformable_im2col_f32(*args)

