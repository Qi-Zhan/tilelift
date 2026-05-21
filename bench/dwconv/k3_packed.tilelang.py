import tilelang
import tilelang.language as T

import torch

import tilelang.layout as TL

D0_0 = T.dynamic("D0_0")
D1_0 = T.dynamic("D1_0")
D2_0 = T.dynamic("D2_0")
D3_0 = T.dynamic("D3_0")

@T.prim_func
def launch_hecbench_master_dwconv_k3_packed_f32(arg0: T.Tensor((D0_0,), T.float32), arg1: T.Tensor((D1_0,), T.float32), arg2: T.Tensor((D2_0,), T.float32), arg3: T.Tensor((D3_0,), T.float32), arg4: T.int32, arg5: T.int32, arg6: T.int32, arg7: T.int32):
    v0 = 255
    v1 = 256
    v2 = arg4 * arg5
    v3 = v2 * arg6
    v4 = v3 * arg7
    v5 = v4 + v0
    v6 = T.truncdiv(v5, v1)
    v7 = T.cast(v6, T.int32)
    with T.Kernel(v7, threads=256) as block_x:
        v8 = 8
        v9 = 7
        v10 = 6
        v11 = 5
        v12 = 4
        v13 = 3
        v14 = 2
        v15 = 1
        v16 = 9
        v17 = 0
        v18 = -1
        v19 = 256
        v20 = 1
        v21 = 0
        v22 = 1.0
        v23 = 0.0
        v24 = -1
        v25 = 256
        v26 = block_x
        v27 = T.cast(v26, T.int32)
        v28 = T.cast(arg5, T.int32)
        v29 = T.cast(arg6, T.int32)
        v30 = T.cast(arg7, T.int32)
        v31 = arg4 * arg5
        v32 = v31 * arg6
        v33 = v32 * arg7
        v34 = T.cast(v33, T.int32)
        v35 = arg6 + v24
        v36 = arg7 + v24
        v37 = v26 * v25
        v41 = v27 * v19
        # v42 = ptr(arg2, _62)
        v47 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v47[i0] = T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) >= (0)), (1.0), (0.0))
        # v49 = ptr(arg1, _77)
        # v50 = ptr(arg0, _82)
        # v52 = ptr(arg1, _89)
        # v53 = ptr(arg0, _93)
        v54 = T.alloc_fragment((256,), T.float32)
        for i0 in T.Parallel(256):
            v54[i0] = T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), (1.0), (0.0))
        # v56 = ptr(arg1, _101)
        # v57 = ptr(arg0, _105)
        # v59 = ptr(arg1, _111)
        # v60 = ptr(arg0, _116)
        # v62 = ptr(arg1, _122)
        # v63 = ptr(arg0, _130)
        # v65 = ptr(arg1, _136)
        # v66 = ptr(arg0, _140)
        # v68 = ptr(arg1, _147)
        # v69 = ptr(arg0, _152)
        # v71 = ptr(arg1, _159)
        # v72 = ptr(arg0, _163)
        # v74 = ptr(arg1, _170)
        # v75 = ptr(arg0, _174)
        # v76 = ptr(arg3, _54)
        for i0 in T.Parallel(256):
            if (((0 + i0) + (v41)) < (v34)):
                arg3[((0 + i0) + (v41))] = ((((((((((T.if_then_else((((0 + i0) + (v41)) < (v34)), arg2[(T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28)))], 0)) + (((T.if_then_else((((T.truncmod((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))) + (-1)) >= (0)), v47[i0], (0.0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) < (0)), (0), (((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) < (0)), (0), ((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) >= (0)), (1.0), (0.0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (1))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) < (0)), (0), (((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)))) * (arg7)), T.int32))) + (T.cast((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))), T.int32)))], 0)))) + (((T.if_then_else((((T.truncmod((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))) + (-1)) >= (0)), v54[i0], (0.0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (2))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)) < (0)), (0), (((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (-1)))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), ((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)), (v36))), T.int32)))], 0)))) + ((v47[i0] * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (3))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) < (0)), (0), ((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)))), T.int32)))], 0)))) + ((T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (4))], 0)) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.truncmod(((0 + i0) + (v41)), (v30))) + ((T.truncmod((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))) * (v30))) + (((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))) * (v29)) * (v30)))], 0)))) + ((v54[i0] * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (5))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), ((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)), (v36))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), v47[i0], (0.0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (6))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)), (v35))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)) < (0)), (0), ((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (-1)))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (1.0), (0.0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (7))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)), (v35))) * (arg7)), T.int32))) + (T.cast((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))), T.int32)))], 0)))) + (((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), v54[i0], (0.0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg1[(((T.truncmod((T.truncdiv((T.truncdiv(((0 + i0) + (v41)), (v30))), (v29))), (v28))) * (9)) + (8))], 0))) * (T.if_then_else((((0 + i0) + (v41)) < (v34)), arg0[(((T.cast((((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6)) * (arg7)), T.int32)) + (T.cast(((T.if_then_else(((((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)) < (arg6)), (((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) - ((T.truncdiv((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))), (arg6))) * (arg6))) + (1)), (v35))) * (arg7)), T.int32))) + (T.cast((T.if_then_else((((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)) < (arg7)), ((((v37) + (T.cast((0 + i0), T.int32))) - ((T.truncdiv(((v37) + (T.cast((0 + i0), T.int32))), (arg7))) * (arg7))) + (1)), (v36))), T.int32)))], 0))))

_compiled_launch_hecbench_master_dwconv_k3_packed_f32 = None
def run(*args):
    global _compiled_launch_hecbench_master_dwconv_k3_packed_f32
    if _compiled_launch_hecbench_master_dwconv_k3_packed_f32 is None:
        _compiled_launch_hecbench_master_dwconv_k3_packed_f32 = tilelang.compile(launch_hecbench_master_dwconv_k3_packed_f32, execution_backend="auto", pass_configs={"tl.disable_data_race_check": True})
    args = tuple(arg.reshape(-1) if hasattr(arg, "dim") and arg.dim() > 1 else arg for arg in args)
    args = tuple(arg.view(torch.int64) if hasattr(arg, "dtype") and arg.dtype == torch.uint64 else arg for arg in args)
    return _compiled_launch_hecbench_master_dwconv_k3_packed_f32(*args)

